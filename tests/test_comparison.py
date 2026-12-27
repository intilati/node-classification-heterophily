import statistics
import unittest
from pathlib import Path

from build_results import DATA, MODELS, chart, collect, gaps, markdown
from summarize import format_metric, read_rows
from tests.test_results import check_grid

ROOT = Path(__file__).resolve().parents[1]


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.rows = read_rows(ROOT / "results")
        self.grid = collect(self.rows)

    def test_followup_has_the_remaining_splits(self):
        check_grid(self, read_rows(ROOT / "results" / "followup.csv"), range(4, 10))
        check_grid(self, self.rows, range(10))
        with self.assertRaisesRegex(ValueError, "one row"):
            collect(self.rows[:-1] + [self.rows[0]])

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
            scores = [
                format_metric([self.grid[d, m, i] for i in range(10)], "test_acc")
                for d in DATA
            ]
            self.assertIn(f"| {name} | {scores[0]} | {scores[1]} |", text)
        for d in DATA:
            self.assertIn(f"{statistics.mean(gaps(self.grid, d)):.2f}", text)
