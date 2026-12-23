"""CPU checks for the from-scratch training protocol."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest

import numpy as np
import torch
from threadpoolctl import threadpool_limits
import dcl_scratch as dcl


class ProtocolTest(unittest.TestCase):
    def test_boundaries(self):
        q = torch.tensor([[.55, .45], [.65, .35], [.8, .2]], requires_grad=True)
        for t, expected in [(89, [0,0,0]), (90, [0,0,1]), (209, [0,0,1]), (210, [0,1,1])]:
            target, hard = dcl.curriculum(q, t, 300, .4)
            self.assertEqual(hard.int().tolist(), expected)
            grad = torch.autograd.grad(target[:,0].sum(), q)[0]
            self.assertTrue(torch.equal(grad[:,0], (~hard).float()))

    def test_first_step(self):
        args = dcl.parser().parse_args([])
        views = [torch.randn(12, n) for n in (4, 5, 9)]
        for arm in dcl.ARMS:
            torch.manual_seed(7)
            model = dcl.DCL([4, 5, 9], 7, arm, 16, 3)
            total, logs = model.objective(views, torch.randn(12,3), 0, args, "noins" not in arm)
            total.backward()
            self.assertTrue(torch.isfinite(logs).all())
            self.assertEqual(model.prior.path_parameters()[0].shape, (7,3))
            self.assertEqual(logs[3].item() == 0, "noins" in arm)
            self.assertGreater(model.query.weight.grad.norm().item(), 0)
            self.assertGreater(model.shared.weight.grad.norm().item(), 0)
            self.assertGreater(model.prior.path_logits.grad.norm().item(), 0)
            self.assertEqual(model.proj[0][0].weight.grad is None, "noins" in arm)

    @patch.dict(dcl.DATA, {"toy": ("unused",19,3,[0,1],[4,5])})
    def test_resume(self):
        args = dcl.parser().parse_args(["--dataset","toy","--epochs","4","--hidden","16",
                                        "--batch","8","--latent","3"])
        views = [torch.rand(19, n) for n in (4, 5)]
        for arm in ("gmm", "path"):
            with TemporaryDirectory() as tmp:
                a, b = Path(tmp)/"a", Path(tmp)/"b"
                a.mkdir()
                b.mkdir()
                dcl.train(args, views, arm, 0, a, {})
                dcl.train(args, views, arm, 0, b, {}, stop=2)
                dcl.train(args, views, arm, 0, b, {})
                np.testing.assert_array_equal(np.load(a/"native.npy"), np.load(b/"native.npy"))
                states = [torch.load(p/"latest.pt", weights_only=True)["model"] for p in (a,b)]
                for key in states[0]:
                    self.assertTrue(torch.equal(states[0][key], states[1][key]), key)


if __name__ == "__main__":
    torch.set_num_threads(2)
    with threadpool_limits(2):
        unittest.main()
