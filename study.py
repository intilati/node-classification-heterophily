"""Train node classifiers. Defaults to the six main models on Roman Empire split 0."""

import argparse
import csv
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from graph_data import HASHES, features, load_graph, operators
from models import CORE, MODELS, Classifier


def metrics(pred, truth, classes):
    cm = torch.bincount(truth * classes + pred, minlength=classes**2).reshape(
        classes, classes
    )
    f1 = 2 * cm.diag().double() / (cm.sum(0) + cm.sum(1)).clamp_min(1)
    return float((pred == truth).double().mean()), float(f1.mean())


def fit(kind, f, s, y, masks, classes, seed, epochs=80):
    """Train with a fixed seed and select the checkpoint on validation loss."""
    if epochs < 1:
        raise ValueError("epochs must be positive")
    torch.manual_seed(seed)
    tr, va, te = masks
    model = Classifier(f["self"].size(1), classes, kind)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    # For single-hop models the messages are already cached, so optimise only training rows.
    keys = {
        "self": ["self"],
        "mix": ["mix"],
        "gcn": ["gcn"],
        "sage": ["self", "mean", "p"],
        "neighbors": ["mean"],
        "shuffle": ["self", "shuffle"],
    }.get(kind, ["self", "mean"])
    local = kind not in ("gcn", "sage")
    train_f = {k: f[k][tr] if local else f[k] for k in keys}
    valid_f = {k: f[k][va] if local else f[k] for k in keys}
    train_y, valid_y = y[tr], y[va]
    best = float("inf")
    state = None
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(train_f, s)
        loss = F.cross_entropy(logits if local else logits[tr], train_y)
        loss.backward()
        optimizer.step()
        if epoch % 5 == 0 or epoch == epochs:
            model.eval()
            with torch.no_grad():
                logits = model(valid_f, s)
                score = F.cross_entropy(logits if local else logits[va], valid_y).item()
            if score < best:
                best, best_epoch = score, epoch
                state = {
                    key: value.detach().clone()
                    for key, value in model.state_dict().items()
                }
    if state is None:
        raise FloatingPointError("No finite validation loss recorded")
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        pred = model(f, s)[te].argmax(1)
    acc, f1 = metrics(pred, y[te], classes)
    return {
        "model": kind,
        "params": sum(v.numel() for v in model.parameters()),
        "best_epoch": best_epoch,
        "val_ce": best,
        "test_acc": acc,
        "macro_f1": f1,
    }


def run(name, splits, models, data, output, epochs=80, seed=2026, *, seeds=None):
    """Use a fixed seed list per split or the original single seed plus split ID."""
    if seeds is not None and (not seeds or len(set(seeds)) != len(seeds)):
        raise ValueError("Provide at least one seed and no duplicates")
    x, y, edges, masks = load_graph(name, data)
    p, s = operators(len(y), edges)
    classes = int(y.max()) + 1
    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    print(name, len(y), "nodes,", len(edges), "edges", flush=True)
    for split in splits:
        selection = tuple(m[split] for m in masks)
        for trial in seeds if seeds is not None else [seed + split]:
            f = features(x, selection[0], p, s, trial)
            for kind in models:
                start = time.monotonic()
                row = {
                    "dataset": name,
                    "split": split,
                    "seed": trial,
                    "epochs": epochs,
                }
                row.update(fit(kind, f, s, y, selection, classes, trial, epochs))
                path = (
                    output / f"{name}_{split:02d}_{kind}_seed{trial}_epochs{epochs}.csv"
                )
                with path.open("w", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    writer.writeheader()
                    writer.writerow(row)
                print(
                    f"{name} {split} seed={trial} {kind:10s} acc={row['test_acc']:.4f} "
                    f"F1={row['macro_f1']:.4f} {time.monotonic() - start:.2f}s",
                    flush=True,
                )
            del f


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets", nargs="+", choices=HASHES, default=["roman_empire"]
    )
    parser.add_argument("--splits", type=int, nargs="+", choices=range(10), default=[0])
    parser.add_argument("--models", nargs="+", choices=MODELS, default=CORE)
    parser.add_argument("--data", default="data")
    parser.add_argument("--output", default="runs")
    parser.add_argument("--epochs", type=int, default=80)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--seed", type=int, default=2026, help="Legacy base seed (plus split ID)"
    )
    group.add_argument("--seeds", type=int, nargs="+", help="Same seeds on every split")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("threads must be positive")
    if args.epochs < 1:
        parser.error("epochs must be positive")
    torch.set_num_threads(args.threads)
    for name in args.datasets:
        run(
            name,
            args.splits,
            args.models,
            args.data,
            args.output,
            args.epochs,
            args.seed,
            seeds=args.seeds,
        )
