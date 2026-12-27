import unittest

import torch

from graph_data import features, operators
from models import MODELS, WIDTHS, Classifier
from study import fit, metrics, run

torch.set_num_threads(1)


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.x = torch.tensor([[0.0, 3.0], [2.0, 1.0], [4.0, 0.0], [0.0, 0.0]])
        self.p, self.s = operators(4, torch.tensor([[0, 1], [1, 2]]))
        self.f = features(
            self.x, torch.tensor([True, True, False, False]), self.p, self.s, 7
        )

    def test_budget_and_gradients(self):
        for kind in MODELS:
            with self.subTest(kind=kind):
                net = Classifier(2, 3, kind)
                self.assertEqual(
                    sum(t.numel() for t in net.parameters()),
                    (2 + 1) * 64 + 65 * 3 - (32 if kind == "sage" else 0),
                )
                out = net(self.f, self.s)
                self.assertEqual(tuple(out.shape), (4, 3))
                out.square().mean().backward()
                self.assertTrue(
                    all(
                        v.grad is not None and v.grad.isfinite().all()
                        for v in net.parameters()
                    )
                )

    def test_split_and_gcn_match_dense_reference(self):
        x = self.f["self"]
        for kind in ["split", "gcn"]:
            net = Classifier(2, 3, kind).eval()
            if kind == "split":
                h = torch.cat(
                    (net.first(x)[:, :32], net.first(self.p.to_dense() @ x)[:, 32:]),
                    dim=1,
                )
                expected = net.out(h.relu())
            else:
                s = self.s.to_dense()
                expected = net.out(s @ net.first(s @ x).relu())
            torch.testing.assert_close(net(self.f, self.s), expected)

    def test_sage_matches_two_dense_mean_layers(self):
        # Include an isolated node, for which only the root term survives.
        net = Classifier(2, 2, "sage").eval()
        x, p = self.f["self"], self.p.to_dense()
        h = net.first(torch.cat((x, p @ x), dim=1)).relu()
        expected = net.out(torch.cat((h, p @ h), dim=1))
        actual = net(self.f, self.s)
        torch.testing.assert_close(actual, expected)
        for classes, expected_count in [(18, 20402), (5, 19557)]:
            model = Classifier(300, classes, "sage")
            self.assertEqual(sum(t.numel() for t in model.parameters()), expected_count)

    def test_width_allocations(self):
        for kind, width in zip(WIDTHS, (64, 48, 32, 16, 0), strict=True):
            with self.subTest(kind=kind):
                net = Classifier(2, 2, kind).eval()
                node = net.first(self.f["self"])
                context = net.first(self.f["mean"])
                hidden = torch.cat((node[:, :width], context[:, width:]), dim=1)
                torch.testing.assert_close(net(self.f, self.s), net.out(hidden.relu()))

    def test_metrics(self):
        acc, f1 = metrics(torch.tensor([1, 0, 0, 0]), torch.tensor([1, 1, 0, 0]), 2)
        self.assertAlmostEqual(acc, 0.75)
        self.assertAlmostEqual(f1, (2 / 3 + 4 / 5) / 2)

    def test_test_label_does_not_affect_checkpoint(self):
        masks = torch.eye(3, dtype=torch.bool)[:, [0, 0, 1, 2]]
        labels = torch.tensor([0, 1, 1, 0])
        for variant in ("split", "gcn", "sage"):
            original = fit(variant, self.f, self.s, labels, masks, 2, 5, 6)
            changed = fit(
                variant, self.f, self.s, torch.tensor([0, 1, 1, 1]), masks, 2, 5, 6
            )
            self.assertEqual(original["best_epoch"], changed["best_epoch"])
            self.assertEqual(original["val_ce"], changed["val_ce"])
            self.assertEqual(original["test_acc"] + changed["test_acc"], 1.0)

    def test_seed_list_is_crossed_with_splits(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        from summarize import read_rows

        masks = tuple(
            m.repeat(10, 1) for m in torch.eye(3, dtype=torch.bool)[:, [0, 0, 1, 2]]
        )
        graph = (
            self.x,
            torch.tensor([0, 1, 1, 0]),
            torch.tensor([[0, 1], [1, 2]]),
            masks,
        )
        with (
            TemporaryDirectory() as output,
            patch("study.load_graph", return_value=graph),
        ):
            run(
                "example",
                [0, 1],
                ["split", "sage"],
                ".",
                output,
                epochs=2,
                seeds=[14, 15],
            )
            rows = read_rows(output)
            self.assertEqual(len(rows), 8)
            for kind in ("split", "sage"):
                pairs = [
                    (int(r["split"]), int(r["seed"]))
                    for r in rows
                    if r["model"] == kind
                ]
                self.assertCountEqual(pairs, [(0, 14), (0, 15), (1, 14), (1, 15)])
            with self.assertRaisesRegex(ValueError, "duplicates"):
                run("example", [0], ["split"], ".", output, seeds=[1, 1])

    def test_invalid_epoch_budget(self):
        with self.assertRaisesRegex(ValueError, "positive"):
            fit("mix", self.f, self.s, None, None, 2, 5, 0)
