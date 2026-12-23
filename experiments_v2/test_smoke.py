"""Synthetic fixtures only, never used by the CLI."""

import tempfile
from pathlib import Path
import json
import torch
import numpy as np
from threadpoolctl import threadpool_limits
from train import parser, train, Prior, ARMS, graph
from check_data import MultiViewVaDE
from components import neighbors, bank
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
    means, _, weights, mu, lv = model.encode(x)
    legacy = graph.old.e
    expected = legacy.geometry(model, x)
    pos, near = graph.geometry([v.detach() for v in means], mu.detach())
    for a, b in zip(pos, legacy.positive_pairs(expected, graph.old.d.GEOMETRY, "cpu")):
        np.testing.assert_allclose(a, b.numpy())
    lp = torch.full((64, 10), -20.0, dtype=torch.double)
    lp[torch.arange(64), torch.arange(64) % 10] = 0.0
    agree = torch.arange(64) % 3 + 4
    neg = graph.negative(lp, agree, near, 4, 6)
    for a, b in zip(
        neg,
        legacy.negative_pairs(
            lp,
            agree,
            torch.tensor(expected["near"]),
            legacy.negative_priority(64, 4, "cpu"),
            0.9,
        ),
    ):
        np.testing.assert_array_equal(a, b.numpy())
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
    cache = graph.inputs(x, 10, root / "six.npz")
    for step in [1, 101, 201]:
        lp, mu, lv, r, _ = graph.infer(model, prior, x, 4, cache, step, 101, 201)
        trace = graph.old.d.trace_input(
            lp,
            legacy.posterior(model, prior, x)[1],
            legacy.positive_pairs(expected, graph.old.d.GEOMETRY, "cpu"),
            legacy.negative_pairs(
                lp,
                legacy.posterior(model, prior, x)[1],
                torch.tensor(expected["near"]),
                legacy.negative_priority(64, 4, "cpu"),
                0.9,
            ),
        )
        np.testing.assert_allclose(
            r.numpy(), graph.old.original.solve_epoch(trace, step)[0], atol=1e-10
        )
    for arm in ["E0", "E1", "E2"]:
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
        initial.initialize(z.numpy(), 4)
        torch.manual_seed(100004)
        order = torch.randperm(64)
        if arm == "E1":
            target = graph.infer(model, initial, x, 4, cache, 1, 101, 201)[3]
            reference = graph.old.d.full.match.BASE_LOSS(
                model, initial, batch, target[order], "em_only"
            )[0]
        else:
            reference = base_loss(model, initial, batch)[0]
        train(
            c,
            dest,
            torch.device("cpu"),
            x,
            deepcopy(model),
            10,
            cache if arm == "E1" else None,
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
    cache = graph.inputs(views, 7, root / "test.npz")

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
                "--raw-start",
                "2",
                "--neighbor-start",
                "3",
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
            cache if "A" in ARMS[arm] else None,
            stop,
        )

    for arm in ARMS:
        run(arm, root / arm)
    for file in ["initial.json", "m001.json", "m002.json", "m003.json"]:
        logs = [json.loads((root / a / file).read_text()) for a in ARMS]
        for key in (
            ["model", "eval_noise"] if file == "initial.json" else ["order", "noise"]
        ):
            assert len({log[key] for log in logs}) == 1
    run("E5", root / "resume", 2)
    run("E5", root / "resume")
    base = None
    for a in ["E5", "resume"]:
        state = torch.load(root / a / "latest.pt", weights_only=False)
        for key in ("model", "prior", "heads"):
            if a == "resume":
                assert all(torch.equal(t, base[key][k]) for k, t in state[key].items())
        base = state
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
    assert len(list(target.glob("*/curve.png"))) == 6
    print("PASS")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp, threadpool_limits(limits=2):
        exercise(Path(tmp))
