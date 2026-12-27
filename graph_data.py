"""Benchmark data loading, split checks and sparse graph operators."""

import hashlib
import urllib.request
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

BASE = (
    "https://raw.githubusercontent.com/yandex-research/heterophilous-graphs/main/data/"
)
HASHES = {
    "roman_empire": "a58ba741d123bf892fe5c872138d07463d75a2e9012360b8dd78ac2d4766d428",
    "amazon_ratings": "4c3a3e3b9d9f6cba0fede4625a00aad8c5721c1a36ed771367f446763241c7dd",
}


def load_graph(name, root):
    """Return features, labels, undirected edge pairs and the ten official masks."""
    if name not in HASHES:
        raise ValueError(f"Unknown benchmark: {name}")
    path = Path(root) / (name + ".npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with urllib.request.urlopen(BASE + path.name, timeout=120) as response:
            raw = response.read()
        if hashlib.sha256(raw).hexdigest() != HASHES[name]:
            raise ValueError(
                "Unexpected file from upstream. Check the source before use."
            )
        # Concurrent runs should never read a partial download.
        with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            tmp.write(raw)
        Path(tmp.name).replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != HASHES[name]:
        raise ValueError(f"Checksum mismatch for {path}")
    with np.load(path, allow_pickle=False) as data:
        x, y, edges, train, val, test = [
            torch.from_numpy(data[k])
            for k in (
                "node_features",
                "node_labels",
                "edges",
                "train_masks",
                "val_masks",
                "test_masks",
            )
        ]
    validate(x, y, edges, (train, val, test))
    return x.float(), y.long(), edges.long(), (train, val, test)


def validate(x, y, edges, masks):
    if x.ndim != 2 or y.ndim != 1 or len(x) != len(y) or not x.isfinite().all():
        raise ValueError("Invalid features or labels")
    if len(masks) != 3 or any(
        m.dtype != torch.bool or m.shape != (10, len(y)) for m in masks
    ):
        raise ValueError("Expected ten boolean masks per partition")
    if not (torch.stack(masks).sum(0) == 1).all() or any(
        not m.any(1).all() for m in masks
    ):
        raise ValueError("Each split must partition nodes into nonempty disjoint sets")
    if (
        edges.ndim != 2
        or edges.shape[1] != 2
        or not edges.numel()
        or edges.min() < 0
        or edges.max() >= len(y)
    ):
        raise ValueError("Invalid node IDs")
    if (edges[:, 0] == edges[:, 1]).any():
        raise ValueError("Input contains self-loops")
    lo, hi = edges.long().sort(dim=1).values.T
    if (lo * len(y) + hi).unique().numel() != len(edges):
        raise ValueError("List each undirected edge exactly once")


def operators(n, edges):
    """Source files list each undirected edge once. P has no self loops, S has them."""
    src, dst = edges.T
    i = torch.cat((src, dst))
    j = torch.cat((dst, src))
    deg = torch.bincount(i, minlength=n).float()

    def sparse(a, b, w):
        return (
            torch.sparse_coo_tensor(torch.stack((a, b)), w, (n, n))
            .coalesce()
            .to_sparse_csr()
        )

    p = sparse(i, j, deg[i].reciprocal())
    ii = torch.arange(n)
    a, b = torch.cat((i, ii)), torch.cat((j, ii))
    scale = (deg + 1).rsqrt()
    return p, sparse(a, b, scale[a] * scale[b])


def features(x, train_mask, p, s, seed):
    # Only training rows set the scale. The topology and all features are visible.
    train = x[train_mask]
    z = (x - train.mean(0)) / train.std(0, unbiased=False).clamp_min(1e-6)
    mean = torch.sparse.mm(p, z)
    perm = torch.randperm(len(z), generator=torch.Generator().manual_seed(seed + 10000))
    return {
        "p": p,
        "self": z,
        "mean": mean,
        "mix": (z + mean) / 2,
        "shuffle": mean[perm],
        "gcn": torch.sparse.mm(s, z),
    }
