import unittest

import torch

from graph_data import features, operators, validate

torch.set_num_threads(1)


class GraphTests(unittest.TestCase):
    def setUp(self):
        self.x = torch.tensor([[0.0, 3.0], [2.0, 1.0], [4.0, 0.0], [0.0, 0.0]])
        self.p, self.s = operators(4, torch.tensor([[0, 1], [1, 2]]))
        self.f = features(
            self.x, torch.tensor([True, True, False, False]), self.p, self.s, 7
        )

    def test_operators_with_isolate(self):
        expected = torch.tensor(
            [[0, 1, 0, 0], [0.5, 0, 0.5, 0], [0, 1, 0, 0], [0, 0, 0, 0]]
        )
        torch.testing.assert_close(self.p.to_dense(), expected)
        a = (expected > 0).float() + torch.eye(4)
        d = a.sum(1).rsqrt().diag()
        torch.testing.assert_close(self.s.to_dense(), d @ a @ d)

    def test_training_statistics_and_shuffle(self):
        torch.testing.assert_close(self.f["self"], self.x - torch.tensor([1.0, 2.0]))
        torch.testing.assert_close(self.f["mean"], self.p.to_dense() @ self.f["self"])
        self.assertCountEqual(self.f["shuffle"].tolist(), self.f["mean"].tolist())

    def test_validate_masks_and_edges(self):
        edges = torch.tensor([[0, 1], [1, 2]])
        masks = [
            m.repeat(10, 1)
            for m in torch.tensor(
                [[1, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=torch.bool
            )
        ]
        y = torch.arange(4)
        validate(self.x, y, edges, masks)
        with self.assertRaisesRegex(ValueError, "exactly once"):
            validate(self.x, y, torch.cat([edges, edges.flip(1)]), masks)
        masks[0][0, 2] = True
        with self.assertRaisesRegex(ValueError, "disjoint"):
            validate(self.x, y, edges, masks)
