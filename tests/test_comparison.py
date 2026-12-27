import re
import statistics
import unittest
from pathlib import Path

from build_results import DATA, MODELS, chart, collect, gaps, markdown, seed_sd
from summarize import format_metric, read_rows
from tests.test_results import check_grid

ROOT = Path(__file__).resolve().parents[1]


class ComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = read_rows(ROOT / "results")
        cls.grid = collect(cls.rows)

    def test_current_and_original_runs_are_separate(self):
        archive = ROOT / "results/archive"
        check_grid(self, read_rows(archive / "followup.csv"), range(4, 10))
        check_grid(self, read_rows(archive), range(10))
        self.assertEqual(len(self.rows), 540)
        for group in self.grid.values():
            for split in range(10):
                seeds = [int(r["seed"]) for r in group if int(r["split"]) == split]
                self.assertCountEqual(seeds, [2026, 2027, 2028])

    def test_independent_cpu_replication(self):
        def key(row):
            return row["dataset"], row["split"], row["model"], row["seed"]

        original = {key(row): row for row in self.rows if row["seed"] == "2026"}
        rows = read_rows(ROOT / "results/replication/seed2026.csv")
        self.assertEqual(len(rows), 180)
        self.assertEqual(set(original), {key(row) for row in rows})
        differences = []
        changed = 0
        for row in rows:
            ref = original[key(row)]
            for field in ("epochs", "params"):
                self.assertEqual(row[field], ref[field])
            differences.append(
                abs(float(row["test_acc"]) - float(ref["test_acc"])) * 100
            )
            changed += row["best_epoch"] != ref["best_epoch"]
        protocol = (ROOT / "docs/protocol.md").read_text(encoding="utf-8")
        self.assertIn(f"{statistics.mean(differences):.3f} percentage points", protocol)
        self.assertIn(f"maximum of {max(differences):.3f}", protocol)
        self.assertEqual(changed, 4)

    def test_incomplete_or_mixed_experiments(self):
        with self.assertRaisesRegex(ValueError, "Missing"):
            collect(self.rows[:-1])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            collect(self.rows[:-1] + [self.rows[0]])
        for change in (
            {"params": "100"},
            {"seed": "123"},
            {"best_epoch": "3"},
            {"epochs": "81"},
            {"val_ce": "nan"},
            {"test_acc": "inf"},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                collect([dict(self.rows[0], **change)] + self.rows[1:])

    def test_accuracy_matches_possible_counts(self):
        for row in self.rows:
            size = 5666 if row["dataset"] == "roman_empire" else 6123
            correct = float(row["test_acc"]) * size
            self.assertAlmostEqual(correct, round(correct))

    def test_seed_variation(self):
        rows = [
            {"split": i, "seed": s, "test_acc": x}
            for i, scores in enumerate([(0.5, 0.6, 0.7), (0.4, 0.6, 0.8)])
            for s, x in enumerate(scores)
        ]
        self.assertAlmostEqual(seed_sd(rows), 15)

    def test_generated_artifacts(self):
        self.assertEqual(
            (ROOT / "docs/differences.svg").read_text(encoding="utf-8"),
            chart(self.grid),
        )
        self.assertEqual(
            (ROOT / "results/summary.md").read_text(encoding="utf-8"),
            markdown(self.grid),
        )

    def test_readme_scores(self):
        text = (ROOT / "README.md").read_text(encoding="utf-8").replace("**", "")
        for m, name in MODELS.items():
            scores = [format_metric(self.grid[d, m], "test_acc") for d in DATA]
            self.assertIn(f"| {name} | {scores[0]} | {scores[1]} |", text)
        for d in DATA:
            self.assertIn(f"{statistics.mean(gaps(self.grid, d)):+.2f}", text)

    def test_report_table(self):
        source = (ROOT / "docs/report.tex").read_text(encoding="utf-8")
        rows = [
            line for line in source.splitlines() if "&" in line and r"\score{" in line
        ]
        order = [
            "mix",
            "split",
            "shuffle",
            "self",
            "self48",
            "self16",
            "neighbors",
            "gcn",
            "sage",
        ]
        for line, model in zip(rows, order, strict=True):
            actual = re.findall(r"\\score\{([0-9.]+)\}\{([0-9.]+)\}", line)
            expected = [
                format_metric(self.grid[d, model], metric)
                for d in DATA
                for metric in ("test_acc", "macro_f1")
            ]
            self.assertEqual([f"{mean} ± {sd}" for mean, sd in actual], expected)
