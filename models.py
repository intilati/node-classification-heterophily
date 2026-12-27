"""Matched hidden widths for graph and feature-only classifiers."""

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
MODELS = ("self", "gcn", "mix", "split", "shuffle", "self48", "self16", "neighbors")


class Classifier(nn.Module):
    """All variants use the exact same parameter shapes and initial weights."""

    def __init__(self, dim, classes, kind):
        super().__init__()
        if kind not in MODELS:
            raise ValueError(f"Unknown model: {kind}")
        self.kind = kind
        self.first = nn.Linear(dim, 64)
        self.out = nn.Linear(64, classes)

    def forward(self, f, s):
        if self.kind in ("mix", "gcn", "self"):
            hidden = self.first(f[self.kind])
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
        return self.out(h)
