"""Summarise per-run files, retaining matched split IDs for paired differences."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
import statistics as st


def read_rows(root):
    paths = sorted(Path(root).glob("*.csv")) if Path(root).is_dir() else [Path(root)]
    rows = []
    for path in paths:
        with path.open(newline="") as stream:
            rows.extend(csv.DictReader(stream))
    if not rows:
        raise ValueError("No run files found")
    return rows


def summarize(rows):
    groups = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        data, model = row["dataset"], row["model"]
        key = int(row["split"]), int(row["seed"]), int(row["epochs"])
        if key in groups[data][model]:
            raise ValueError("Duplicate run")
        groups[data][model][key] = row
    for data, models in sorted(groups.items()):
        if (
            len(
                {
                    int(run["epochs"])
                    for runs in models.values()
                    for run in runs.values()
                }
            )
            > 1
        ):
            raise ValueError("Use a separate results directory for each epoch budget")
        if len({v["params"] for runs in models.values() for v in runs.values()}) > 1:
            raise ValueError("Parameter budgets do not match")
        print(f"\n{data}     |  Mean ± sample SD in %")
        print(f"{'model':<12} {'runs':>5} {'accuracy':>17} {'macro F1':>17}")
        for name, values in sorted(models.items()):

            def stat(metric):
                x = [float(row[metric]) * 100 for row in values.values()]
                return (
                    f"{st.mean(x):.2f} ± {st.stdev(x):.2f}"
                    if len(x) > 1
                    else f"{x[0]:.2f}"
                )

            print(
                f"{name:<12} {len(values):>5} {stat('test_acc'):>17} {stat('macro_f1'):>17}"
            )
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
