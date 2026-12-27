"""Summarise per-run files, retaining matched split IDs for paired differences."""

import argparse
import csv
import statistics as st
from collections import defaultdict
from pathlib import Path


def read_rows(root):
    paths = sorted(Path(root).glob("*.csv")) if Path(root).is_dir() else [Path(root)]
    rows = []
    for path in paths:
        with path.open(newline="") as stream:
            rows.extend(csv.DictReader(stream))
    if not rows:
        raise ValueError("No run files found")
    return rows


def format_metric(rows, key):
    percentages = [float(row[key]) * 100 for row in rows]
    center = f"{st.mean(percentages):.2f}"
    if len(percentages) == 1:
        return center
    return f"{center} ± {st.stdev(percentages):.2f}"


def summarize(rows):
    groups = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        if any(not 0.0 <= float(row[k]) <= 1.0 for k in ("test_acc", "macro_f1")):
            raise ValueError("Expected metrics between zero and one")
        data, model = row["dataset"], row["model"]
        key = int(row["split"]), int(row["seed"]), int(row["epochs"])
        if key in groups[data][model]:
            raise ValueError("Duplicate run")
        groups[data][model][key] = row
    for data, models in sorted(groups.items()):
        dataset_rows = [row for runs in models.values() for row in runs.values()]
        if len({int(row["epochs"]) for row in dataset_rows}) != 1:
            raise ValueError("Use a separate results directory for each epoch budget")
        if len({int(row["params"]) for row in dataset_rows}) != 1:
            raise ValueError("Parameter budgets do not match")
        print(f"\n{data}     |  Mean ± sample SD in %")
        print(f"{'model':<12} {'runs':>5} {'accuracy':>17} {'macro F1':>17}")
        for name, values in sorted(models.items()):
            acc = format_metric(values.values(), "test_acc")
            f1 = format_metric(values.values(), "macro_f1")
            print(f"{name:<12} {len(values):>5} {acc:>17} {f1:>17}")
        if "split" in models:
            for other in ("mix", "self", "shuffle"):
                common = sorted(models["split"].keys() & models.get(other, {}).keys())
                if common:
                    diff = [
                        100
                        * (
                            float(models["split"][j]["test_acc"])
                            - float(models[other][j]["test_acc"])
                        )
                        for j in common
                    ]
                    print(
                        f"split minus {other} | {st.mean(diff):+.2f} pp | "
                        f"positive on {sum(x > 0 for x in diff)}/{len(diff)} matched runs"
                    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", nargs="?", default="runs")
    summarize(read_rows(p.parse_args().source))
