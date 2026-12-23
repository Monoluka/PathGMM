"""Synthetic fixtures only, never used by the CLI."""

import csv
import tempfile
from pathlib import Path
import json
import torch
import numpy as np
from threadpoolctl import threadpool_limits
from train import parser, train, Prior, ARMS
from check_data import MultiViewVaDE
from components import neighbors, bank, AttentionFusion, mean_contrast
from consensus import view_neighbors, vote
from settings import Settings


def regression(root):
    from objective import base_loss, contrast_loss, Latent
    from pairs import prepare_epoch
    from components import projections, instance_loss
    from path_gmm import analytic_logp

    torch.manual_seed(4)
    x = [torch.rand(64, 8) for _ in range(6)]
    model = MultiViewVaDE([8] * 6, 10, [20], 10)
    prior = Prior(10)
    prior.initialize(np.random.default_rng(4).normal(size=(64, 10)), 4)
    _, _, _, mu, lv = model.encode(x)
    cfg = Settings(positive="consensus", scale="fixed", alpha=1.0, temperature=0.05)
    ids = neighbors(x, 5)
    ctx = bank(cfg, prior, analytic_logp(prior, mu, lv).exp(), ids)
    ref = prepare_epoch(cfg, 0, model, prior, x, ids)

    def contrast(context):
        return contrast_loss(
            cfg,
            prior,
            Latent(mu, lv, None),
            context,
            torch.arange(64),
            torch.Generator().manual_seed(1),
            torch.Generator().manual_seed(2),
        )[0]

    b = contrast(ctx)
    assert torch.equal(b, contrast(ref))
    b.backward()
    assert prior.second_biases.grad.norm() > 0 and model.view_logits.grad.norm() > 0
    model.zero_grad()
    heads = projections(model, 128, 4)
    instance_loss(
        heads,
        [enc[:-1](v) for enc, v in zip(model.encoders, x)],
        model.view_logits.softmax(0),
        0.5,
    ).backward()
    assert all(head[0].weight.grad.norm() > 0 for head in heads)
    assert model.view_logits.grad.norm() > 0
    assert all(enc[0].weight.grad.norm() > 0 for enc in model.encoders)
    assert all(enc[-1].weight.grad is None for enc in model.encoders)
    model.zero_grad()
    fusion = AttentionFusion(model, 128, 4)
    features, _, m, l, fused = fusion(model, x)
    torch.testing.assert_close(m, mu)
    torch.testing.assert_close(l, lv)
    fusion.contrast(features, fused, 0.5).backward()
    assert fusion.query.weight.grad.norm() > 0
    assert all(enc[-1].weight.grad.norm() > 0 for enc in model.encoders)
    model.zero_grad()
    means, _, _, m, _ = model.encode(x)
    mean_contrast(means, m, 0.5).backward()
    assert all(enc[-1].weight.grad[:10].norm() > 0 for enc in model.encoders)
    for arm in ARMS:
        torch.manual_seed(100004)
        order = torch.randperm(64)
        batch = [v[order] for v in x]
        dest = root / ("compare" + arm)
        dest.mkdir()
        c = parser().parse_args(
            ["--dataset", "UCI6", "--experiment", arm, "--epochs", "1", "--seed", "4"]
        )
        from copy import deepcopy

        # Align both implementations with the training entry's sampled initial centers.
        initial = Prior(10)
        z = (
            mu
            + torch.randn(mu.shape, generator=torch.Generator().manual_seed(40005))
            * (0.5 * lv).exp()
        )
        initial.initialize(z.detach().numpy(), 4)
        torch.manual_seed(100004)
        order = torch.randperm(64)
        reference = base_loss(model, initial, batch)[0]
        train(
            c,
            dest,
            torch.device("cpu"),
            x,
            deepcopy(model),
            10,
        )
        np.testing.assert_allclose(
            json.loads((dest / "m001.json").read_text())["total"],
            reference.item(),
            rtol=1e-7,
        )


def exercise(root):
    torch.set_num_threads(2)
    regression(root)
    torch.manual_seed(0)
    x = torch.rand(60, 10)
    for k in [7, 10, 31, 40]:
        prior = Prior(k)
        prior.initialize(x.numpy(), 0)
        assert prior.path_parameters()[0].shape == (k, 10)
        assert torch.allclose(
            prior.responsibilities(x).sum(1), torch.ones(60, dtype=torch.double)
        )
        torch.linalg.cholesky(prior.path_parameters()[1])
    views = [torch.rand(60, 8) for _ in range(6)]
    ids = neighbors(views, 5)
    assert torch.equal(ids, view_neighbors(views, 5))
    p = torch.softmax(x, 1)
    assert torch.equal(
        bank(Settings(scale="fixed"), Prior(10), p, ids).suggestions, vote(p, ids)
    )
    views = views[:2]

    def run(arm, folder, stop=None):
        torch.manual_seed(123)
        model = MultiViewVaDE([8, 8], 10, [16], 7)
        c = parser().parse_args(
            [
                "--dataset",
                "Cal2",
                "--experiment",
                arm,
                "--epochs",
                "3",
                "--delay",
                "1",
                "--delay-ins",
                "1",
            ]
        )
        folder.mkdir(exist_ok=True)
        train(
            c,
            folder,
            torch.device("cpu"),
            views,
            model,
            7,
            stop=stop,
        )

    for arm, modules in ARMS.items():
        run(arm, root / arm)
        first = json.loads((root / arm / "m001.json").read_text())
        active = json.loads((root / arm / "m002.json").read_text())
        assert first["w_contrast"] == first["w_instance"] == 0
        assert (active["w_contrast"] > 0) == ("B" in modules)
        assert (active["w_instance"] > 0) == ("C" in modules)
    for file in ["initial.json", "m001.json", "m002.json", "m003.json"]:
        logs = [json.loads((root / a / file).read_text()) for a in ARMS]
        for key in (
            ["model", "eval_noise"] if file == "initial.json" else ["order", "noise"]
        ):
            assert len({log[key] for log in logs}) == 1
    for arm in ("E6_BC", "E9_BC1", "E10_BC2"):
        dest = root / ("resume_" + arm)
        run(arm, dest, 2)
        run(arm, dest)
        base = torch.load(root / arm / "latest.pt", weights_only=False)
        state = torch.load(dest / "latest.pt", weights_only=False)
        for key in ("model", "prior", "heads"):
            assert (state[key] is None) == (base[key] is None)
            for k, t in (state[key] or {}).items():
                assert torch.equal(t, base[key][k])
    # Exercise offline evaluation on temporary fixtures only.
    from unittest.mock import patch
    from scipy.io import savemat
    import summarize

    mat = root / "fixture.mat"
    savemat(mat, {"Y": np.arange(60) % 7})
    target = root / "report" / "Cal2" / "s0"
    target.mkdir(parents=True)
    for arm in ARMS:
        folder = target / arm
        (root / arm).rename(folder)
        (folder / "config.json").write_text(
            json.dumps({"dataset": "Cal2", "seed": 0, "experiment": arm, "epochs": 3})
        )
    with (
        patch.object(summarize, "files", return_value=(mat, None)),
        patch.dict(summarize.SPECS, {"Cal2": ("fixture", 60, 7)}),
    ):
        summarize.main(root / "report")
    assert len(list((root / "report").glob("*.csv"))) == 6
    assert len(list(target.glob("*/curve.png"))) == len(ARMS)
    with (root / "report" / "contributions.csv").open(encoding="utf-8-sig") as f:
        pairs = {(r["arm"], r["baseline"]) for r in csv.DictReader(f)}
    assert pairs >= {
        ("E7_C1", "E11_F"), ("E8_C2", "E7_C1"),
        ("E9_BC1", "E12_BF"), ("E10_BC2", "E9_BC1"),
        ("E2", "E0"), ("E4", "E0"), ("E6_BC", "E0"),
        ("E6_BC", "E2"), ("E6_BC", "E4"),
    }
    print("PASS")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp, threadpool_limits(limits=2):
        exercise(Path(tmp))
