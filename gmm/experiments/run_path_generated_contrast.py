"""Paired ten-round continuation with generated positive and negative examples."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import run_path_middle_example as paths
from experiments import run_r_reliable_input_em as original
from experiments.run_r_fixed_target_absorption import network_parameters, optimizer_for
from experiments.run_r_m_absorption_probe import posterior_kl


OUT = ROOT / 'results/path_generated_contrast'
START = paths.EPOCH
ROUNDS = 10
READOUTS = (0, 5, 10)
TEMPERATURE = .2
WEIGHT = .1
CONFIDENCE = .9
MIN_COSINE = .3
DRAW_ATTEMPTS = 16
ARMS = ('baseline', 'first_independent', 'first_shared', 'second_independent', 'second_shared')
e, d = original.e, original.d
raw_file = original.r.screen.evidence.OUT / 'raw_unaligned.npz'
graph_file = original.screen.raw.OUT / 'graph_support2.npz'


def protocol():
    OUT.mkdir(exist_ok=True)
    inputs = [raw_file, graph_file, original.SCREEN / 'summary.json', e.ref.HCL_ROOT / 'data/handwritten.mat']
    inputs += [paths.SOURCE / f'seed{seed}' / name for seed in paths.SEEDS
               for name in ('latest_checkpoint.pt', 'fresh_E300.npz')]
    value = {
        'source': str(paths.SOURCE), 'seeds': list(paths.SEEDS), 'start': START, 'rounds': ROUNDS,
        'arms': list(ARMS), 'readouts': list(READOUTS), 'temperature': TEMPERATURE, 'weight': WEIGHT,
        'confidence': CONFIDENCE, 'cosine_floor': MIN_COSINE, 'draw_attempts': DRAW_ATTEMPTS,
        'teacher': 'frozen starting fusion model and path prior; no gradients to generated points',
        'selection': 'anchor analytic P >= .9; rank alternate paths by frozen P; first admissible draw in highest-ranked eligible path. Positive and both negatives must have target point posterior >= .9 and cosine to starting anchor >= .3.',
        'pairing': 'same positive, negative path, selected row, draw index and floor perturbation for the two noise arms. Positive floor noise is independent of negative floor noise. Both negatives must pass the same filter.',
        'base': 'historical refreshed graph/raw4/input correction E; detached R; same reconstruction, .1 VaDE and .5 posterior KL with original Adam/RNG',
        'main_metric': 'sampled-z model ACC at shared round 10 with archived evaluation noise; analytic P and fresh R supplementary',
        'labels_only_after_predictions': True,
        'hashes': {str(p): e.base.fingerprint(p) for p in [Path(__file__), Path(paths.__file__), *inputs]},
    }
    location = OUT / 'protocol.json'
    if location.exists():
        assert json.loads(location.read_text(encoding='utf-8')) == value
    else:
        paths.write_json(location, value)
    return value


def load_start(seed, views, device):
    model, prior, _ = e.ref.create_models(seed, views, device)
    cp = torch.load(paths.SOURCE / f'seed{seed}' / 'latest_checkpoint.pt', map_location='cpu', weights_only=False)
    assert cp['epoch'] == START
    model.load_state_dict(cp['model'])
    prior.load_state_dict(cp['prior'])
    return model, prior, cp


@torch.no_grad()
def point_confidence(prior, points, target):
    shape = points.shape[:-1]
    labels = target.expand(shape).reshape(-1)
    assert len(labels) == points.numel() // points.shape[-1]
    return torch.cat([prior.responsibilities(z).gather(1, c[:, None]).flatten()
                      for z, c in zip(points.reshape(-1, points.shape[-1]).split(4096), labels.split(4096))]).reshape(shape)


@torch.no_grad()
def generate(prior, path, noise, floor):
    first, second = path // prior.second_layer, path % prior.second_layer
    hidden = (prior.first_transforms[first] @ noise.unsqueeze(-1)).squeeze(-1) + prior.first_biases[first]
    output = (prior.second_transforms[second] @ hidden.unsqueeze(-1)).squeeze(-1) + prior.second_biases[second]
    return output + prior.covariance_floor ** .5 * floor


@torch.no_grad()
def build_banks(seed, model, prior, views):
    lp, _, mu, _, _ = d.full.ORIGINAL_POSTERIOR(model, prior, views, need_consensus=False)
    source = lp.argmax(1)
    keep = lp.max(1).values.exp() >= CONFIDENCE
    n, dim = mu.shape
    rng = torch.Generator(device=mu.device).manual_seed(seed + 81300)
    center = F.normalize(mu.double(), dim=-1)[:, None, None, :]
    candidates = torch.arange(10, device=mu.device)[None].expand(n, -1)
    first_changed = (candidates // 5 != source[:, None] // 5) & (candidates % 5 == source[:, None] % 5)
    second_changed = (candidates // 5 == source[:, None] // 5) & (candidates % 5 != source[:, None] % 5)
    targets = {layer: lp.masked_fill(~valid, -torch.inf).argsort(dim=1, descending=True, stable=True)[:, :count, None]
               for layer, valid, count in [('first', first_changed, 1), ('second', second_changed, 4)]}
    banks = {layer: [] for layer in targets}
    summaries = {layer: [] for layer in targets}
    for _ in range(ROUNDS):
        for layer, target in targets.items():
            shape = (n, target.shape[1], DRAW_ATTEMPTS, dim)
            positive_noise, independent_noise, positive_floor, negative_floor = [
                torch.randn(shape, generator=rng, device=mu.device, dtype=lp.dtype) for _ in range(4)]
            pos = generate(prior, source[:, None, None], positive_noise, positive_floor)
            shared = generate(prior, target, positive_noise, negative_floor)
            independent = generate(prior, target, independent_noise, negative_floor)
            points = (pos, independent, shared)
            grade = [point_confidence(prior, point, component)
                     for point, component in zip(points, (source[:, None, None], target, target))]
            cosine = [(F.normalize(point, dim=-1) * center).sum(-1) for point in points]
            valid = torch.stack([(p >= CONFIDENCE) & (s >= MIN_COSINE)
                                 for p, s in zip(grade, cosine)]).all(0)
            active = valid.flatten(1).any(1) & keep
            assert active.sum() > 0, (seed, layer)
            index = valid.flatten(1).long().argmax(1)
            row = torch.arange(n, device=mu.device)
            selected = [point.flatten(1, 2)[row, index].detach() for point in points]
            selected_path = target.squeeze(-1)[row, index // DRAW_ATTEMPTS]
            assert torch.all((first_changed if layer == 'first' else second_changed)[row, selected_path])
            banks[layer].append((active, *selected))
            summaries[layer].append({
                'eligible_real_anchors': int(keep.sum()), 'selected': int(active.sum()),
                'cosine_means': [float(s.flatten(1)[row, index][active].mean()) for s in cosine],
                'point_p_means': [float(p.flatten(1)[row, index][active].mean()) for p in grade],
                'negative_counts': torch.bincount(selected_path[active], minlength=10).tolist(),
                'bank_hashes': [e.base.tensor_sha(t) for t in (active, source, selected_path, *selected)],
            })
    return banks, summaries


@torch.no_grad()
def refreshed_r(model, prior, views, priority):
    graph = e.geometry(model, views)
    logp, agreement, *_ = d.full.ORIGINAL_POSTERIOR(model, prior, views)
    positive = e.positive_pairs(graph, d.GEOMETRY, views[0].device)
    near = torch.as_tensor(graph['near'], device=views[0].device)
    negative = e.negative_pairs(logp, agreement, near, priority, .9)
    trace = d.trace_input(logp, agreement, positive, negative)
    result, stats = original.solve_epoch(trace, START + 1)
    assert stats['converged'], stats
    return torch.as_tensor(result, device=logp.device, dtype=logp.dtype)


def contrastive(mu, ids, bank, mode):
    active, positive, independent, shared = bank
    active = active[ids]
    negative = independent if mode == 'independent' else shared
    pos = F.cosine_similarity(mu, positive[ids])
    neg = F.cosine_similarity(mu, negative[ids])
    terms = F.softplus((neg - pos) / TEMPERATURE)
    return (terms * active).sum() / active.sum().clamp_min(1)


@torch.no_grad()
def predict(model, prior, views, epsilon, priority, destination):
    logp, _, mu, lv, _ = d.full.ORIGINAL_POSTERIOR(model, prior, views, need_consensus=False)
    native = prior.log_joint(mu + epsilon * (.5 * lv).exp()).argmax(1)
    r = refreshed_r(model, prior, views, priority)
    np.savez_compressed(destination, model=native.cpu().numpy(), P=logp.argmax(1).cpu().numpy(), R=r.argmax(1).cpu().numpy())
    return r


def train_arm(seed, arm, views, device, priority, banks):
    dest = OUT / f'seed{seed}' / arm
    dest.mkdir(exist_ok=True)
    completed = dest / 'training.json'
    if completed.exists():
        return json.loads(completed.read_text(encoding='utf-8'))
    started = perf_counter()
    model, prior, cp = load_start(seed, views, device)
    epsilon = cp['eval_epsilon'].to(device)
    optimizer = optimizer_for(model, prior)
    optimizer.load_state_dict(cp['optimizer'])
    network = network_parameters(model)
    torch.set_rng_state(cp['cpu_rng'])
    if device.type == 'cuda':
        torch.cuda.set_rng_state(cp['cuda_rng'], device)
    del cp
    epoch_rows = []
    target = predict(model, prior, views, epsilon, priority, dest / 'predictions0.npz')
    with np.load(paths.SOURCE / f'seed{seed}' / 'fresh_E300.npz') as saved:
        np.testing.assert_array_equal(target.cpu().numpy(), saved['r'])
    for step in range(1, ROUNDS + 1):
        if target is None:
            target = refreshed_r(model, prior, views, priority)
        model.train()
        order = torch.randperm(len(target), device=device)
        noise = hashlib.sha256()
        losses = []
        for batch_id, ids in enumerate(order.split(200)):
            optimizer.zero_grad(set_to_none=True)
            loss, _, _, rec, reg, ctx = d.full.match.BASE_LOSS(model, prior, [x[ids] for x in views], target[ids], 'em_only')
            fit, _ = posterior_kl(prior, ctx['mu'], ctx['lv'], target[ids])
            base = loss + .5 * fit
            added = base.new_zeros(())
            if arm != 'baseline':
                layer, mode = arm.split('_')
                added = contrastive(ctx['mu'], ids, banks[layer][step - 1], mode)
                if step == 1 and batch_id == 0:
                    excluded = [*model.decoders.parameters(), *prior.parameters()]
                    gradients = torch.autograd.grad(added, (ctx['mu'], model.view_logits, *excluded), retain_graph=True, allow_unused=True)
                    assert float(gradients[0].norm()) > 0 and float(gradients[1].norm()) > 0
                    assert all(item is None for item in gradients[2:])
                    base_grad = torch.autograd.grad(base, ctx['mu'], retain_graph=True)[0]
                    paths.write_json(dest / 'first_batch_gradient.json', {
                        'fusion_logits_norm': float(gradients[1].norm()),
                        'mu_norm': float(gradients[0].norm()),
                        'weighted_mu_grad_ratio_to_base': float(WEIGHT * gradients[0].norm() / base_grad.norm()),
                        'decoder_and_prior_contrast_grad': False,
                    })
            total = base + WEIGHT * added
            assert torch.isfinite(total)
            total.backward()
            torch.nn.utils.clip_grad_norm_(network, 100., error_if_nonfinite=True)
            torch.nn.utils.clip_grad_norm_(prior.parameters(), 100., error_if_nonfinite=True)
            optimizer.step()
            noise.update(ctx['noise'].detach().cpu().numpy().tobytes())
            losses.append(torch.stack([base.detach(), rec.detach(), reg.detach(), fit.detach(), added.detach()]))
        epoch_rows.append({'order': e.base.tensor_sha(order), 'noise': noise.hexdigest(),
                           'losses': torch.stack(losses).mean(0).cpu().tolist()})
        target = None
        if step in READOUTS:
            target = predict(model, prior, views, epsilon, priority, dest / f'predictions{step}.npz')
            print(f'seed={seed} arm={arm} step={step} time={perf_counter()-started:.1f}s', flush=True)
    torch.save({'model': model.state_dict(), 'prior': prior.state_dict()}, dest / 'final.pt')
    paths.write_json(completed, epoch_rows)
    return epoch_rows


def train_seed(seed, views, device):
    folder = OUT / f'seed{seed}'
    folder.mkdir(exist_ok=True)
    if (folder / 'audit.json').exists():
        return
    model, prior, cp = load_start(seed, views, device)
    del cp
    banks, summaries = build_banks(seed, model, prior, views)
    del model, prior
    paths.write_json(folder / 'generation.json', summaries)
    print(seed, {layer: [int(min(x['selected'] for x in items)), int(max(x['selected'] for x in items))]
                 for layer, items in summaries.items()}, flush=True)
    priority = e.negative_priority(len(views[0]), seed, device)
    runs = [train_arm(seed, arm, views, device, priority, banks) for arm in ARMS]
    for rows in runs[1:]:
        for row, base in zip(rows, runs[0]):
            assert (row['order'], row['noise']) == (base['order'], base['noise'])
    files = [folder / arm / f'predictions{step}.npz' for arm in ARMS for step in READOUTS]
    paths.write_json(folder / 'audit.json', {'rng_pairs': ROUNDS * (len(ARMS) - 1), 'labels_loaded': False,
                                            'predictions': {str(f): e.base.fingerprint(f) for f in files}})


def evaluate(configuration):
    for path, digest in configuration['hashes'].items():
        assert e.base.fingerprint(Path(path)) == digest
    predictions = {}
    for seed in paths.SEEDS:
        folder = OUT / f'seed{seed}'
        audit = json.loads((folder / 'audit.json').read_text(encoding='utf-8'))
        assert len(audit['predictions']) == len(ARMS) * len(READOUTS)
        for arm in ARMS:
            for step in READOUTS:
                file = folder / arm / f'predictions{step}.npz'
                assert e.base.fingerprint(file) == audit['predictions'][str(file)]
                with np.load(file) as readout:
                    predictions[seed, arm, step] = dict(readout)
    _, truth = e.ref.read_data('uci6', torch.device('cpu'))
    labels = np.unique(truth)
    rows = []
    for seed in paths.SEEDS:
        for step in READOUTS:
            control = predictions[seed, 'baseline', step]['model']
            confusion = np.zeros((10, 10), dtype=int)
            np.add.at(confusion, (control, np.searchsorted(labels, truth)), 1)
            indices, assignment = linear_sum_assignment(confusion, maximize=True)
            assert np.array_equal(indices, np.arange(10))
            baseline_good = labels[assignment][control] == truth
            for arm in ARMS:
                pred = predictions[seed, arm, step]
                correct = labels[assignment][pred['model']] == truth
                rows.append({'seed': seed, 'added_epochs': step, 'arm': arm,
                             **{name: e.base.evaluate_labels(value, truth) for name, value in pred.items()},
                             'fixes': int((~baseline_good & correct).sum()),
                             'harms': int((baseline_good & ~correct).sum())})
    paths.write_json(OUT / 'summary.json', rows)
    lines = ['# 路径 GMM 受控生成对比', '', 'UCI6 种子 6、5、7，从同一个第 300 轮存档各追加 10 轮。主指标为固定采样噪声的模型 ACC。纠错和误伤按同轮基线的簇对齐统计。', '',
             '| 方法 | 模型 ACC | 解析 P ACC | 最终 R ACC | 相对基线纠错 / 误伤 |', '|---|---:|---:|---:|---:|']
    for arm in ARMS:
        pick = [row for row in rows if row['arm'] == arm and row['added_epochs'] == ROUNDS]
        model, p, r = [np.mean([row[name]['acc'] for row in pick]) for name in ('model', 'P', 'R')]
        fixes, harms = [sum(row[name] for row in pick) for name in ('fixes', 'harms')]
        lines.append(f'| {arm} | {model:.3%} | {p:.3%} | {r:.3%} | {fixes} / {harms} |')
    lines += ['', '## 逐种子模型 ACC', '', '| 种子 | 追加轮数 | 基线 | 换第一层独立 | 换第一层共享 | 换第二层独立 | 换第二层共享 |', '|---|---:|---:|---:|---:|---:|---:|']
    for seed in paths.SEEDS:
        for step in READOUTS:
            acc = [f"{x['model']['acc']:.2%}" for x in rows if x['seed'] == seed and x['added_epochs'] == step]
            lines.append(f"| {seed} | {step} | {' | '.join(acc)} |")
    (OUT / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=['train', 'report'])
    parser.add_argument('--seed', type=int, choices=paths.SEEDS)
    args = parser.parse_args()
    torch.set_num_threads(2)
    configuration = protocol()
    if args.phase == 'report':
        evaluate(configuration)
        return
    assert torch.cuda.is_available(), 'Continuation requires the original GPU RNG state'
    device = torch.device('cuda')
    with np.load(raw_file) as file:
        original.r.RAW = file['probabilities']
    with np.load(graph_file) as file:
        original.GRAPH = dict(file)
    original.CHOICE = e.read(original.SCREEN / 'summary.json')['selected_for_EM']
    original.ACTIVE = True
    views = e.features_only(device)
    for seed in (paths.SEEDS if args.seed is None else [args.seed]):
        train_seed(seed, views, device)


if __name__ == '__main__':
    main()
