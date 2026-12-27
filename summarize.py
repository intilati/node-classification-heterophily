"""Average repeated seeds within each split before comparing models."""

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


def by_split(rows, key="test_acc"):
    scores = defaultdict(dict)
    for row in rows:
        value = float(row[key])
        if not 0 <= value <= 1:
            raise ValueError("Expected metrics between zero and one")
        split, seed = int(row["split"]), int(row["seed"])
        if seed in scores[split]:
            raise ValueError("Duplicate run")
        scores[split][seed] = 100 * value
    return scores


def split_means(rows, key="test_acc"):
    return {i: st.mean(group.values()) for i, group in by_split(rows, key).items()}


def format_metric(rows, key):
    values = list(split_means(rows, key).values())
    center = f"{st.mean(values):.2f}"
    if len(values) == 1:
        return center
    return f"{center} ± {st.stdev(values):.2f}"


def paired_differences(left, right):
    a, b = by_split(left), by_split(right)
    if a.keys() != b.keys() or any(a[i].keys() != b[i].keys() for i in a):
        raise ValueError("Models must have matching splits and seeds")
    return [st.mean(a[i][s] - b[i][s] for s in a[i]) for i in sorted(a)]


def summarize(rows):
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        groups[row["dataset"]][row["model"]].append(row)
    for data, models in sorted(groups.items()):
        dataset_rows = [r for runs in models.values() for r in runs]
        if len({int(r["epochs"]) for r in dataset_rows}) != 1:
            raise ValueError("Use a separate results directory for each epoch budget")
        budgets = {
            int(r["params"]) + (32 if r["model"] == "sage" else 0) for r in dataset_rows
        }
        if len(budgets) != 1:
            raise ValueError("Parameter budgets do not match")
        print(f"\n{data} | mean ± sample SD across splits (%)")
        print(f"{'model':<12} {'runs':>5} {'accuracy':>17} {'macro F1':>17}")
        for name, values in sorted(models.items()):
            acc = format_metric(values, "test_acc")
            f1 = format_metric(values, "macro_f1")
            print(f"{name:<12} {len(values):>5} {acc:>17} {f1:>17}")
        if "split" in models:
            for other in (
                "mix",
                "self",
                "shuffle",
                "sage",
                "gcn",
                "self48",
                "self16",
                "neighbors",
            ):
                if other in models:
                    diff = paired_differences(models["split"], models[other])
                    print(
                        f"split minus {other} | {st.mean(diff):+.2f} pp | "
                        f"positive on {sum(x > 0 for x in diff)}/{len(diff)} splits"
                    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", nargs="?", default="runs")
    summarize(read_rows(p.parse_args().source))
