import unittest
import numpy as np
import pandas as pd
import torch
from circprio.model import SetHead, predict, ranked
from circprio.encoders import GTrunk, IPETrunk, tokens
from circprio.objective import losses


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(12)
        self.d = pd.DataFrame(
            dict(candidate_id=list("cab"), gene=["A", "A", "B"], fold=0)
        )
        self.x = np.random.default_rng(42).normal(size=(3, 384)).astype("f")
        self.h = {0: SetHead(384)}

    def test_labels_ignored(self):
        a = predict(self.d, self.x, self.h)
        b = predict(self.d.assign(label=[0, 1, -1]), self.x, self.h)
        np.testing.assert_array_equal(a, b)

    def test_tie_break(self):
        self.assertEqual(ranked(self.d, [0, 0, 1]).candidate_id.tolist(), list("acb"))

    def test_invalid(self):
        for d in [self.d.assign(fold=[0, 1, 0]), self.d.assign(candidate_id=["a"] * 3)]:
            with self.assertRaises(ValueError):
                predict(d, self.x, self.h)
        with self.assertRaises(ValueError):
            predict(self.d, self.x[:2], self.h)

    def test_partition(self):
        d = pd.DataFrame(dict(gene="A", candidate_id=range(513), fold=0))
        x = np.tile(self.x, (171, 1))
        np.testing.assert_allclose(
            predict(d, x, self.h), predict(d, x, self.h, batch=2), atol=2e-6
        )

    def test_branches(self):
        self.assertEqual(tokens(np.zeros((1, 2, 400))).shape, (1, 802))
        self.assertEqual(GTrunk()(torch.zeros(1, 10)).shape, (1, 128))
        z = IPETrunk()(torch.empty(0, 9), torch.tensor([[-1]]), torch.zeros(1, 3, 5))
        self.assertTrue(torch.isfinite(z).all())
        self.assertEqual(z.shape, (1, 128))

    def test_unlabeled_mask(self):
        z = torch.tensor([[0.0, 1.0, -3.0]], requires_grad=True)
        loss = losses(
            z,
            np.array([[0, 1, 2]]),
            np.array([1, 0, -1]),
            np.ones(3, bool),
            1.0,
            0.5,
            True,
        )
        loss.backward()
        self.assertEqual(z.grad[0, 2].item(), 0)
