"""Check the complete experiment, then rebuild the split summaries and figure."""

import argparse
import csv
import math
import statistics as st
from collections import defaultdict
from itertools import product
from pathlib import Path

from summarize import by_split, format_metric, paired_differences, read_rows

ROOT = Path(__file__).resolve().parent
DATA = {"roman_empire": "Roman Empire", "amazon_ratings": "Amazon Ratings"}
MODELS = {
    "self": "Node features only (64/0)",
    "gcn": "GCN",
    "sage": "GraphSAGE-Mean",
    "mix": "Early averaging",
    "split": "Separate projections (32/32)",
    "shuffle": "Shuffled neighbours",
    "self48": "48/16",
    "self16": "16/48",
    "neighbors": "Neighbour mean only (0/64)",
}
SEEDS = (2026, 2027, 2028)
SPLITS = range(10)
FIELDS = [
    "dataset",
    "split",
    "seed",
    "epochs",
    "model",
    "params",
    "best_epoch",
    "val_ce",
    "test_acc",
    "macro_f1",
]


def collect(rows):
    """Require a unique row for every (dataset, model, split, seed)."""
    expected = set(product(DATA, MODELS, SPLITS, SEEDS))
    grid = defaultdict(list)
    for row in rows:
        d, m, i, seed = (
            row["dataset"],
            row["model"],
            int(row["split"]),
            int(row["seed"]),
        )
        key = d, m, i, seed
        if key not in expected:
            raise ValueError(f"Unexpected or duplicate run {key}")
        expected.remove(key)
        params = 20434 if d == "roman_empire" else 19589
        if int(row["params"]) != params - (32 if m == "sage" else 0):
            raise ValueError(f"Incorrect parameter count for {key}")
        if int(row["epochs"]) != 80 or int(row["best_epoch"]) not in range(5, 81, 5):
            raise ValueError(f"Unexpected training or checkpoint epoch for {key}")
        loss = float(row["val_ce"])
        if not math.isfinite(loss) or loss < 0:
            raise ValueError(f"Invalid validation loss for {key}")
        if not all(0 <= float(row[k]) <= 1 for k in ("test_acc", "macro_f1")):
            raise ValueError(f"Invalid test metric for {key}")
        grid[d, m].append(row)
    if expected:
        raise ValueError(f"Missing {len(expected)} runs, including {min(expected)}")
    return dict(grid)


def gaps(grid, d, other="mix"):
    return paired_differences(grid[d, "split"], grid[d, other])


def seed_sd(rows):
    """Mean across splits of the within-split sample SD in accuracy points."""
    return st.mean(st.stdev(g.values()) for g in by_split(rows).values())


def markdown(grid):
    lines = [
        "# Node Classification Under Heterophily",
        "",
        "[Per-run CSV](runs.csv) · [Protocol](../docs/protocol.md) · [Report](report.pdf)",
        "",
        "Each estimate uses ten official splits. Within a split, the score is the mean of three seeds (2026, 2027, 2028). The ± value is the sample standard deviation across the ten split means. Seed SD is the average of the ten within-split accuracy standard deviations in percentage points.",
        "",
        "## Paired differences in test accuracy",
        "",
        "Subtract the comparison model from the 32/32 model on the same split and seed. Positive values favour 32/32. Wins, ties and losses count splits after averaging the three paired differences.",
        "",
        "| 32/32 compared with | Roman Empire (pp) | W / T / L | Amazon Ratings (pp) | W / T / L |",
        "|---|---:|---:|---:|---:|",
    ]
    for m, label in MODELS.items():
        if m == "split":
            continue
        row = [label]
        for d in DATA:
            diff = gaps(grid, d, m)
            wins = sum(x > 1e-10 for x in diff)
            losses = sum(x < -1e-10 for x in diff)
            row.extend(
                [f"{st.mean(diff):+.2f}", f"{wins} / {10 - wins - losses} / {losses}"]
            )
        lines.append("| " + " | ".join(row) + " |")
    lines += [
        "",
        "![Separate projections versus averaging by split](../docs/differences.svg)",
        "",
    ]
    for d, title in DATA.items():
        lines += [
            f"## {title}",
            "",
            "| Model (node/mean units) | Parameters | Test accuracy (%) | Macro F1 (%) | Seed SD (pp) |",
            "|---|---:|---:|---:|---:|",
        ]
        for m, name in MODELS.items():
            rows = grid[d, m]
            acc, f1 = (format_metric(rows, k) for k in ("test_acc", "macro_f1"))
            lines.append(
                f"| {name} | {int(rows[0]['params']):,} | {acc} | {f1} | {seed_sd(rows):.2f} |"
            )
        lines.append("")
    lines += [
        "The splits share nodes. The variation here describes these benchmarks. It cannot establish what caused a difference between the two datasets. Only the validation loss selected training checkpoints. All widths are reported.",
        "",
        "The [seed 2026 replication](replication/seed2026.csv) is a separate cross-machine check. The 540 runs also exclude the [original pilot](archive/pilot.csv) and [follow-up](archive/followup.csv). Those used one seed per split. The archived files have overlapping settings with the new experiment and must be analysed separately.",
        "",
    ]
    return "\n".join(lines)


def chart(grid):
    """Draw the ten paired effects on a common scale without external packages."""
    vals = {d: gaps(grid, d) for d in DATA}
    all_values = [v for group in vals.values() for v in group]
    lo = min(-2, math.floor((min(all_values) - 0.6) / 2) * 2)
    hi = max(2, math.ceil((max(all_values) + 0.8) / 2) * 2)

    def y(v):
        return 347 - 247 * (v - lo) / (hi - lo)

    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 980 420" width="980" height="420" role="img" aria-labelledby="title desc">',
        '<title id="title">Separate projections minus early averaging</title>',
        '<desc id="desc">Paired differences in test accuracy for each split, averaged over three seeds. Positive values favour separation.</desc>',
        '<rect width="980" height="420" rx="13" fill="#0b1726"/>',
        '<g font-family="Arial, Helvetica, sans-serif" fill="#e8f0f9">',
        '<text x="30" y="38" font-size="22" font-weight="bold">Separate projections minus early averaging</text>',
        '<text x="30" y="65" font-size="16" fill="#bbcede">Test accuracy difference in percentage points, averaged over three seeds</text>',
    ]
    for tick in range(lo, hi + 1, 2):
        colour = "#a9c1d2" if tick == 0 else "#273e52"
        lines += [
            f'<path d="M67 {y(tick):.1f}H952" stroke="{colour}"/>',
            f'<text x="50" y="{y(tick) + 5:.1f}" font-size="14" text-anchor="end">{tick}</text>',
        ]
    for i in SPLITS:
        lines.append(
            f'<text x="{110 + 88 * i}" y="374" text-anchor="middle" font-size="15">{i}</text>'
        )
    lines.append(
        '<text x="506" y="401" text-anchor="middle" font-size="16">Official split ID</text>'
    )
    for (d, title), colour, cy in zip(
        DATA.items(), ("#57e5cf", "#ffb36a"), (32, 60), strict=True
    ):
        lines += [
            f'<circle cx="745" cy="{cy}" r="5" fill="{colour}"/>',
            f'<text x="758" y="{cy + 5}" font-size="16" fill="{colour}">{title}</text>',
        ]
        for i, v in enumerate(vals[d]):
            x = 110 + 88 * i
            lines += [
                f'<rect x="{x - 22}" y="{y(v) - 24:.2f}" width="44" height="16" fill="#0b1726"/>',
                f'<circle cx="{x}" cy="{y(v):.2f}" r="5" fill="{colour}"/>',
                f'<text x="{x}" y="{y(v) - 11:.2f}" fill="{colour}" font-size="14" text-anchor="middle">{v:+.2f}</text>',
            ]
    return "\n".join(lines + ["</g></svg>", ""])


def save_csv(grid, dest):
    with dest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        for pair in product(DATA, MODELS):
            writer.writerows(
                sorted(grid[pair], key=lambda r: (int(r["split"]), int(r["seed"])))
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "results/runs.csv")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = collect(read_rows(args.source))
    if not args.check:
        save_csv(data, ROOT / "results/runs.csv")
    for name, content in (
        ("results/summary.md", markdown(data)),
        ("docs/differences.svg", chart(data)),
    ):
        path = ROOT / name
        if args.check:
            if path.read_text(encoding="utf-8") != content:
                raise SystemExit(f"Stale file: {name}")
        else:
            path.write_text(content, encoding="utf-8")
