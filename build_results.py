"""Build the published comparison from the original pilot and follow-up CSVs."""

import argparse
import statistics as st
from pathlib import Path

from summarize import format_metric, read_rows

DATA = {"roman_empire": "Roman Empire", "amazon_ratings": "Amazon Ratings"}
MODELS = {
    "self": "Node features only",
    "gcn": "Two-layer GCN",
    "mix": "Early averaging",
    "split": "Separate projections",
    "shuffle": "Shuffled neighbour summaries",
}
ROOT = Path(__file__).resolve().parent


def collect(rows):
    """Reject unpaired or mixed settings instead of silently dropping a split."""
    grid = {(r["dataset"], r["model"], int(r["split"])): r for r in rows}
    expected = {(d, m, i) for d in DATA for m in MODELS for i in range(10)}
    if len(rows) != len(expected) or set(grid) != expected:
        raise ValueError("The comparison needs one row per model, dataset and split")
    for (ds, _, i), row in grid.items():
        if int(row["seed"]) != 2026 + i or int(row["epochs"]) != 80:
            raise ValueError("Unexpected seed or epoch budget")
        if int(row["params"]) != (20434 if ds == "roman_empire" else 19589):
            raise ValueError("Wrong parameter count")
        if not all(0 <= float(row[key]) <= 1 for key in ("macro_f1", "test_acc")):
            raise ValueError("Expected metric fractions")
    return grid


def gaps(grid, d):
    return [
        100
        * (
            float(grid[d, "split", i]["test_acc"])
            - float(grid[d, "mix", i]["test_acc"])
        )
        for i in range(10)
    ]


def markdown(grid):
    lines = [
        "# All ten official splits",
        "",
        "Splits 0–3 form the original pilot. Splits 4–9 repeat the same comparison without changing the learning rate, model width, training budget or checkpoint criterion.",
        "",
        "[Pilot CSV](pilot.csv) · [Follow-up CSV](followup.csv) · [Protocol](../docs/protocol.md)",
        "",
        "## Separate projections minus early averaging",
        "",
        "| Graph | Pilot (pp) | Follow-up (pp) | All splits (pp) | Wins / ties / losses |",
        "|---|---:|---:|---:|---:|",
    ]
    for ds, label in DATA.items():
        diff = gaps(grid, ds)
        lines.append(
            f"| {label} | {st.mean(diff[:4]):+.2f} | {st.mean(diff[4:]):+.2f} | {st.mean(diff):+.2f} | {sum(g > 0 for g in diff)} / {diff.count(0)} / {sum(g < 0 for g in diff)} |"
        )
    lines.extend(
        [
            "",
            "A positive difference favours separate projections. Differences are computed in percentage points from the unrounded accuracies of two runs with the same graph, split and seed. A tie means exactly equal test accuracy.",
            "",
            "![Paired accuracy differences for each of the ten splits](../docs/differences.svg)",
            "",
        ]
    )
    for ds, label in DATA.items():
        lines.extend(
            [
                f"## {label}",
                "",
                "| Model | Accuracy (%) | Macro F1 (%) |",
                "|---|---:|---:|",
            ]
        )
        for model, description in MODELS.items():
            subset = [grid[ds, model, i] for i in range(10)]
            lines.append(
                f"| {description} | {format_metric(subset, 'test_acc')} | {format_metric(subset, 'macro_f1')} |"
            )
        lines.append("")
    lines.extend(
        [
            "The tables give means and sample standard deviations across ten overlapping partitions, with one initialisation per partition. These numbers summarise performance on two graphs. They do not estimate uncertainty across new graphs.",
            "",
            "## Recompute",
            "",
            "Run `python summarize.py results` for both phases, or `python summarize.py results/followup.csv` for the follow-up alone. Run `python build_results.py --check` to check the tables and figure against the CSVs. All three commands use only the Python standard library.",
            "",
        ]
    )
    return "\n".join(lines)


def chart(grid):
    diff = {ds: gaps(grid, ds) for ds in DATA}
    if any(abs(x) > 10 or x < -3 for group in diff.values() for x in group):
        raise ValueError("Resize the y-axis before drawing these data")
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 980 436" width="980" height="436" role="img" aria-labelledby="title desc">',
        '<title id="title">Accuracy difference by official split</title>',
        '<desc id="desc">Positive values favour separate projections over averaging. Each point represents a paired difference in percentage points.</desc>',
        '<rect width="980" height="436" fill="#0b1726" rx="16"/>',
        '<g font-family="Arial, Helvetica, sans-serif" fill="#f3f7fc">',
        '<text x="32" y="38" font-size="22" font-weight="bold">Separate projections minus early averaging</text>',
        '<text x="32" y="65" font-size="16" fill="#bed0e1">Test accuracy difference in percentage points</text>',
        '<g text-anchor="middle" font-size="15">',
        '<rect x="76" y="106" width="344" height="262" rx="5" fill="#12273c"/>',
        '<text x="248" y="96" fill="#a9c4d9">Pilot</text>',
        '<text x="678" y="96" fill="#a9c4d9">Follow-up</text>',
    ]
    for tick in range(-2, 11, 2):
        y = 309 - 19 * tick
        color = "#aac2d5" if tick == 0 else "#254057"
        lines.extend(
            [
                f'<path d="M76 {y}H936" stroke="{color}" stroke-width="1"/>',
                f'<text x="46" y="{y + 5}" fill="#b1c7d9">{tick}</text>',
            ]
        )
    for j in range(10):
        lines.append(f'<text x="{119 + 86 * j}" y="389" fill="#b1c7d9">{j}</text>')
    lines.append('<text x="506" y="417" fill="#d5e5ed">Official split ID</text></g>')
    for (ds, label), color, cy in zip(
        DATA.items(), ["#57e5cf", "#ffb36a"], [32, 61], strict=True
    ):
        lines.extend(
            [
                f'<circle cx="712" cy="{cy}" r="5" fill="{color}"/>',
                f'<text x="727" y="{cy + 5}" font-size="16" fill="{color}">{label}</text>',
            ]
        )
        for i, value in enumerate(diff[ds]):
            x, y = 119 + 86 * i, 309 - 19 * value
            lines.append(f'<circle cx="{x}" cy="{y:.2f}" r="5.5" fill="{color}"/>')
            lines.append(
                f'<text x="{x}" y="{y - 12:.2f}" font-size="14" text-anchor="middle" fill="{color}">{value:+.2f}</text>'
            )
    return "\n".join(lines + ["</g></svg>", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = collect(read_rows(ROOT / "results"))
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
