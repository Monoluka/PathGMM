"""Checks for the replacement experiment using label-free synthetic views."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import dcl_bc as bc


class ReplacementTest(unittest.TestCase):
    @patch.dict(bc.dcl.DATA, {"fixture": ("unused", 23, 7, [0,1,2], [4,6,3])})
    def test_replacement_and_resume(self):
        torch.manual_seed(0)
        x = [torch.rand(23, d) for d in (4,6,3)]
        knn = bc.neighbors(x, 5)
        args = bc.parser().parse_args(["--epochs","4","--batch","9","--latent","5","--hidden","12"])
        args.dataset = "fixture"
        with TemporaryDirectory() as tmp, patch.object(
            bc.dcl, "curriculum", side_effect=AssertionError("old prototype target used")
        ), patch.object(
            bc.dcl.DCL, "objective", side_effect=AssertionError("old objective used")
        ):
            a, b = Path(tmp)/"full", Path(tmp)/"resume"
            a.mkdir()
            b.mkdir()
            bc.train(args,x,knn,"path",0,a,{})
            bc.train(args,x,knn,"path",0,b,{},stop=2)
            bc.train(args,x,knn,"path",0,b,{})
            for epoch in range(1,5):
                file = f"m{epoch:03d}.json"
                self.assertEqual((a/file).read_bytes(), (b/file).read_bytes())
                row = bc.json.loads((a/file).read_text())
                self.assertGreater(row["B"],0)
                self.assertGreater(row["instance"],0)
                self.assertEqual(row["active"],1)
                self.assertAlmostEqual(row["total"],row["rec"]+row["kl"]+row["B"]+row["instance"],places=5)
            np.testing.assert_array_equal(np.load(a/"native.npy"),np.load(b/"native.npy"))
            states = [torch.load(p/"latest.pt",weights_only=True)["model"] for p in (a,b)]
            for name in states[0]:
                self.assertTrue(torch.equal(states[0][name],states[1][name]),name)

    def test_consensus_and_gradients(self):
        args = bc.parser().parse_args([])
        cfg = bc.Settings(positive="consensus", scale="fixed", alpha=1., temperature=.05)
        for nviews in [3,6]:
            torch.manual_seed(1)
            x = [torch.rand(16,5) for _ in range(nviews)]
            model = bc.dcl.DCL([5]*nviews,7,"path",12,5)
            p = torch.eye(7,dtype=torch.double)
            ids = torch.zeros(7,nviews,5,dtype=torch.long)
            ids[:,nviews//2+1:] = 1
            self.assertTrue((bc.bank(cfg,model.prior,p,ids).suggestions == 0).all())
            ids[:,nviews//2] = 2
            self.assertTrue((bc.bank(cfg,model.prior,p,ids).suggestions == -1).all())
            ctx = bc.bank(cfg,model.prior,bc.posterior(model,x),bc.neighbors(x,5))
            h,f,mu,lv,_ = model.encode(x)
            b = bc.contrast_loss(cfg,model.prior,bc.Latent(mu,lv,mu),ctx,torch.arange(16),
                                torch.Generator().manual_seed(3),torch.Generator().manual_seed(4))[0]
            c = model.instance(h,f,args.tau)
            for loss, params in [(b,[model.prior.first_biases,model.shared.weight]),
                                 (c,[model.query.weight,model.proj[0][0].weight])]:
                for g in torch.autograd.grad(loss, params,retain_graph=True):
                    self.assertTrue(torch.isfinite(g).all() and g.norm()>0)


if __name__ == "__main__":
    torch.set_num_threads(2)
    with threadpool_limits(2):
        unittest.main()
