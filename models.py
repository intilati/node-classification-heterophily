"""Node classifiers for the aggregation and width experiments."""

import torch
import torch.nn.functional as F
from torch import nn

# Number of hidden channels reserved for the node's own features.
SELF_WIDTH = {
    "self": 64,
    "self48": 48,
    "split": 32,
    "self16": 16,
    "neighbors": 0,
    "shuffle": 32,
}
CORE = ("self", "gcn", "mix", "split", "shuffle", "sage")
WIDTHS = ("self", "self48", "split", "self16", "neighbors")
MODELS = CORE + ("self48", "self16", "neighbors")


class Classifier(nn.Module):
    """All models use a 64-input output layer, including two-layer GraphSAGE."""

    def __init__(self, dim, classes, kind):
        super().__init__()
        if kind not in MODELS:
            raise ValueError(f"Unknown model: {kind}")
        self.kind = kind
        # GraphSAGE learns from [self, neighbour mean] at both layers.
        # Halving its hidden width leaves only 32 fewer bias parameters.
        self.first = nn.Linear(2 * dim, 32) if kind == "sage" else nn.Linear(dim, 64)
        self.out = nn.Linear(64, classes)

    def forward(self, f, s):
        if self.kind in ("mix", "gcn", "self"):
            hidden = self.first(f[self.kind])
        elif self.kind == "sage":
            # Equivalent to applying one linear layer to [X, P @ X], without
            # copying all node features into a new tensor on every epoch.
            own, other = self.first.weight.chunk(2, dim=1)
            hidden = F.linear(f["self"], own, self.first.bias) + F.linear(
                f["mean"], other
            )
        elif self.kind == "neighbors":
            hidden = self.first(f["mean"])
        else:
            k = SELF_WIDTH[self.kind]
            w, b = self.first.weight, self.first.bias
            m = f["shuffle"] if self.kind == "shuffle" else f["mean"]
            ego = F.linear(f["self"], w[:k], b[:k])
            context = F.linear(m, w[k:], b[k:])
            hidden = torch.cat((ego, context), dim=1)
        h = F.dropout(F.relu(hidden), p=0.4, training=self.training)
        if self.kind == "gcn":
            # S @ (H @ W) + b is equivalent to (S @ H) @ W + b.
            return torch.sparse.mm(s, F.linear(h, self.out.weight)) + self.out.bias
        if self.kind == "sage":
            h = torch.cat((h, torch.sparse.mm(f["p"], h)), dim=1)
        return self.out(h)
