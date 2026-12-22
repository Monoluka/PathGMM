"""Check whether the first-layer sharing relation predicts intermediate similarity."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import run_r_constrained_em as clustering


SOURCE = ROOT / 'results/r_reliable_input_correction/filename_amendment/full_em/candidate'
OUT = ROOT / 'results/path_middle_example'
SEEDS = (6, 5, 7)
DRAWS = 32
LAYOUTS = 2048
EPOCH = 300


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def digest(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else clustering.base.fingerprint(path)


def path_choices(layout):
    """Return arrays indexed by the anchor's physical component ID."""
    inverse = np.argsort(layout.ravel())
    first, second = np.divmod(inverse, layout.shape[1])
    other_second = np.stack([np.flatnonzero(np.arange(5) != b) for b in second])
    return (
        layout[first[:, None], other_second],
        layout[1 - first, second],
        layout[(1 - first)[:, None], other_second],
    )


def sample_paths(prior, noise, floor_noise):
    """The leading noise axes broadcast over first and second path indices."""
    hidden = torch.einsum('aij,...abj->...abi', prior.first_transforms, noise)
    hidden = hidden + prior.first_biases[:, None, :]
    generated = torch.einsum('bij,...abj->...abi', prior.second_transforms, hidden)
    return generated + prior.second_biases + prior.covariance_floor ** 0.5 * floor_noise


def statistics(gaps):
    positive_middle, middle_negative, positive_second, second_negative = gaps
    return {
        'positive_gt_middle': float((positive_middle > 0).mean()),
        'middle_gt_negative': float((middle_negative > 0).mean()),
        'complete_order': float(((positive_middle > 0) & (middle_negative > 0)).mean()),
        'positive_middle_gap': float(positive_middle.mean()),
        'middle_negative_gap': float(middle_negative.mean()),
        'positive_gt_second_only': float((positive_second > 0).mean()),
        'second_only_gt_negative': float((second_negative > 0).mean()),
        'second_only_negative_gap': float(second_negative.mean()),
    }


def summarize(scores, anchors, layouts):
    middle_ids, second_ids, negative_ids = path_choices(np.arange(10).reshape(2, 5))
    rows = np.arange(len(anchors))[:, None, None]
    draws = np.arange(DRAWS)[None, :, None]
    positive = scores[rows, draws, anchors[:, None, None]]
    middle = scores[rows, draws, middle_ids[anchors, None, :]]
    second = scores[rows, draws, second_ids[anchors, None, None]]
    negative = scores[rows, draws, negative_ids[anchors, None, :]]
    gaps = [positive - middle, middle - negative, positive - second, second - negative]

    # In every layout, use the same anchors and generated scores. Pool only
    # within each anchor path first, so permutation scoring is inexpensive.
    wins = np.zeros((10, 10, 10))
    counts = np.bincount(anchors, minlength=10)
    per_path = []
    for path in range(10):
        mask = anchors == path
        if not mask.any():
            continue
        per_path.append({'path': [path // 5 + 1, path % 5 + 1], 'n': int(counts[path]),
                         **statistics([gap[mask] for gap in gaps])})
        subset = scores[mask]
        wins[path] = (subset[..., :, None] > subset[..., None, :]).mean(axis=(0, 1))
    actual = wins[np.arange(10)[:, None], middle_ids, negative_ids].mean(axis=1)
    result = statistics(gaps)
    np.testing.assert_allclose(np.average(actual, weights=counts), result['middle_gt_negative'])
    shuffled = []
    for layout in layouts:
        middle_ids, _, negative_ids = path_choices(layout)
        rates = wins[np.arange(10)[:, None], middle_ids, negative_ids].mean(axis=1)
        shuffled.append(np.average(rates, weights=counts))
    shuffled = np.array(shuffled)
    return {**result, 'per_path': per_path, 'random_mean': float(shuffled.mean()),
            'random_q95': float(np.quantile(shuffled, .95)),
            'random_at_or_above_actual': float((shuffled >= result['middle_gt_negative']).mean())}, shuffled


@torch.no_grad()
def diagnose(seed, views, layouts):
    folder = SOURCE / f'seed{seed}'
    model, prior, _ = clustering.ref.create_models(seed, views, views[0].device)
    checkpoint = torch.load(folder / 'latest_checkpoint.pt', map_location='cpu', weights_only=False)
    assert checkpoint['epoch'] == EPOCH
    model.load_state_dict(checkpoint['model'])
    prior.load_state_dict(checkpoint['prior'])
    assert (prior.first_layer, prior.second_layer) == (2, 5)
    before = clustering.model_sha(model, prior)
    logp, _, mu, _, _ = clustering.posterior(model, prior, views, need_consensus=False)
    anchors = logp.argmax(dim=1).cpu().numpy()
    with np.load(folder / 'fresh_E300.npz') as saved:
        np.testing.assert_array_equal(anchors, saved['logp'].argmax(axis=1))
        np.testing.assert_allclose(logp.cpu().numpy(), saved['logp'], atol=1e-7, rtol=1e-7)
    assert mu.shape == (2000, 10)

    # Verify both affine passes and the extra floor noise against path_parameters.
    prior.cpu()
    means, covariances, _ = prior.path_parameters()
    zeros = torch.zeros((1, 1, 10), dtype=torch.float64)
    centers = sample_paths(prior, zeros, zeros).reshape(10, 10)
    torch.testing.assert_close(centers, means)
    basis = torch.eye(10, dtype=torch.float64)[:, None, None, :]
    affine = sample_paths(prior, basis, zeros).reshape(10, 10, 10) - means
    floor = sample_paths(prior, zeros, basis).reshape(10, 10, 10) - means
    torch.testing.assert_close(torch.einsum('kpi,kpj->pij', affine, affine)
                               + torch.einsum('kpi,kpj->pij', floor, floor), covariances)

    rng = torch.Generator().manual_seed(782000 + seed)
    mu = F.normalize(mu.cpu().double(), dim=-1)
    saved_arrays = {'anchors': anchors}
    results = {}
    for mode, shape in [('shared', (1, 1)), ('independent', (2, 5))]:
        noise = torch.randn((len(mu), DRAWS, *shape, 10), generator=rng, dtype=torch.float64)
        floor_noise = torch.randn(noise.shape, generator=rng, dtype=noise.dtype)
        generated = sample_paths(prior, noise, floor_noise).reshape(len(mu), DRAWS, 10, 10)
        scores = torch.einsum('ni,ndpi->ndp', mu, F.normalize(generated, dim=-1)).numpy()
        assert np.isfinite(scores).all()
        results[mode], random_rates = summarize(scores, anchors, layouts)
        saved_arrays[f'{mode}_scores'] = scores
        saved_arrays[f'{mode}_random_rates'] = random_rates
    np.savez_compressed(OUT / f'seed{seed}.npz', **saved_arrays)
    assert clustering.model_sha(model, prior) == before
    return results


def report(results, proceed):
    lines = [
        '# 路径 GMM 中例关系验证', '',
        'UCI 六视图。固定可靠输入邻域纠错版第 300 轮模型，使用融合均值和解析后验最大路径。每个锚点生成 32 轮样本，每轮覆盖十条物理路径。按余弦相似度排序，每个真实样本权重相同。生成与判断全程只读取输入特征和模型。', '',
        '中例和负例用相同的第二层编号配对。共享噪声条件下，两次高斯噪声（仿射基础噪声和协方差稳定项的噪声）都在各路径之间复用。随机对照对同一套相似度应用 2048 个随机布局。随机布局 95% 分位仅作参照。', '',
        '| 种子 | 噪声 | 正>中 | 中>负 | 完整顺序 | 随机中>负均值 | 随机95%分位 | 正−中相似度 | 中−负相似度 | 只共享第二层>负 |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for seed, modes in results.items():
        for mode, row in modes.items():
            noise = '共享' if mode == 'shared' else '独立'
            lines.append(f"| {seed} | {noise} | {row['positive_gt_middle']:.2%} | {row['middle_gt_negative']:.2%} | {row['complete_order']:.2%} | {row['random_mean']:.2%} | {row['random_q95']:.2%} | {row['positive_middle_gap']:+.4f} | {row['middle_negative_gap']:+.4f} | {row['second_only_gt_negative']:.2%} |")
    lines += ['', '共同噪声为主检查，独立噪声用于观察采样敏感性。'
              + ('满足三组检查条件，进入配对训练。' if proceed else '三组结果未同时满足进入配对训练的条件。')]
    for seed, modes in results.items():
        for mode, row in modes.items():
            noise = '共享' if mode == 'shared' else '独立'
            lines += ['', f'## 种子 {seed} · {noise}噪声', '',
                      '| 锚点路径 | 样本数 | 正>中 | 中>负 | 完整顺序 | 正−中相似度 | 中−负相似度 | 只共享第二层>负 |',
                      '|---|---:|---:|---:|---:|---:|---:|---:|']
            for path in row['per_path']:
                a, b = path['path']
                lines.append(f"| ({a},{b}) | {path['n']} | {path['positive_gt_middle']:.2%} | {path['middle_gt_negative']:.2%} | {path['complete_order']:.2%} | {path['positive_middle_gap']:+.4f} | {path['middle_negative_gap']:+.4f} | {path['second_only_gt_negative']:.2%} |")
    (OUT / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    paths = [SOURCE / f'seed{seed}' / name for seed in SEEDS
             for name in ('latest_checkpoint.pt', 'fresh_E300.npz')]
    paths.append(clustering.ref.HCL_ROOT / 'data/handwritten.mat')
    protocol = {
        'seeds': SEEDS, 'epoch': EPOCH, 'draws_per_anchor': DRAWS, 'random_layouts': LAYOUTS,
        'anchor': 'fused mean and analytic P argmax in physical path order',
        'score': 'cosine to generated point, same alternate second index for middle/negative',
        'gate': 'shared-noise positive>middle and middle>negative rates both exceed 0.5, and middle>negative exceeds shuffled mean, in each seed',
        'labels_loaded': False, 'training': 'conditional, three paired arms, 20 rounds',
        'inputs': {str(path): digest(path) for path in paths},
    }
    write_json(OUT / 'protocol.json', protocol)
    rng = np.random.default_rng(782101)
    layouts = np.stack([rng.permutation(10).reshape(2, 5) for _ in range(LAYOUTS)])
    views = clustering.features_only(device)
    results = {}
    for seed in SEEDS:
        results[seed] = diagnose(seed, views, layouts)
        print(seed, {mode: {key: row[key] for key in ('positive_gt_middle', 'middle_gt_negative', 'random_mean')}
                     for mode, row in results[seed].items()}, flush=True)
    shared = [modes['shared'] for modes in results.values()]
    proceed = all(row['positive_gt_middle'] > .5 and row['middle_gt_negative'] > max(.5, row['random_mean'])
                  for row in shared)
    assert all(digest(path) == protocol['inputs'][str(path)] for path in paths)
    write_json(OUT / 'summary.json', {'results': results, 'proceed_to_training': proceed})
    report(results, proceed)
    print({'proceed_to_training': proceed}, flush=True)


if __name__ == '__main__':
    main()
