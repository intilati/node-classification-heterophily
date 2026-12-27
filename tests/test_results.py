import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from summarize import read_rows, summarize

RESULTS = Path(__file__).resolve().parents[1] / "results" / "archive"


def check_grid(test, rows, split_ids):
    names = ("roman_empire", "amazon_ratings")
    models = ("self", "gcn", "mix", "split", "shuffle")
    expected = {(d, s, m) for d in names for s in split_ids for m in models}
    actual = {(r["dataset"], int(r["split"]), r["model"]) for r in rows}
    test.assertEqual(actual, expected)
    test.assertEqual(len(rows), len(expected))
    for row in rows:
        test.assertEqual(int(row["seed"]), 2026 + int(row["split"]))
        test.assertEqual(int(row["epochs"]), 80)
        test.assertIn(int(row["best_epoch"]), range(5, 81, 5))
        test.assertGreater(float(row["val_ce"]), 0)
        for metric in ("test_acc", "macro_f1"):
            test.assertTrue(0 <= float(row[metric]) <= 1)
        classes = 18 if row["dataset"] == "roman_empire" else 5
        test.assertEqual(int(row["params"]), 301 * 64 + 65 * classes)


class ResultTests(unittest.TestCase):
    def test_pilot(self):
        rows = read_rows(RESULTS / "pilot.csv")
        check_grid(self, rows, range(4))
        stream = StringIO()
        with redirect_stdout(stream):
            summarize(rows)
        self.assertIn("split minus mix | +7.73 pp", stream.getvalue())
        self.assertIn("split minus mix | -0.72 pp", stream.getvalue())

    def test_invalid_metrics(self):
        rows = read_rows(RESULTS / "pilot.csv")
        for value in ("nan", "-0.01", "82"):
            with self.assertRaisesRegex(ValueError, "between zero and one"):
                summarize([dict(rows[0], macro_f1=value)])

    def test_guard_against_mixed_or_repeated_runs(self):
        rows = read_rows(RESULTS / "pilot.csv")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            summarize(rows + [rows[-1]])
        with self.assertRaisesRegex(ValueError, "epoch budget"):
            summarize([rows[0], dict(rows[1], epochs="5")])
        with self.assertRaisesRegex(ValueError, "Parameter"):
            summarize([rows[0], dict(rows[1], params="10")])

    def test_three_seeds_are_not_three_independent_splits(self):
        from summarize import format_metric, paired_differences

        a = [
            {"split": split, "seed": seed, "test_acc": score}
            for split, scores in enumerate(((0.3, 0.4, 0.5), (0.8, 0.9, 1.0)))
            for seed, score in enumerate(scores)
        ]
        b = [dict(r, test_acc=0.5) for r in reversed(a)]
        self.assertEqual(format_metric(a, "test_acc"), "65.00 ± 35.36")
        diff = paired_differences(a, b)
        self.assertAlmostEqual(diff[0], -10)
        self.assertAlmostEqual(diff[1], 40)
        with self.assertRaisesRegex(ValueError, "matching splits and seeds"):
            paired_differences(a, b[:-1])
