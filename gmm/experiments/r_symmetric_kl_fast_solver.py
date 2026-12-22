"""Sparse SKL E inference with exact row responses and bounded Newton roots.

Same objective as run_r_graph_divergence_probe; no label access.
"""
import time
import numpy as np
from scipy.special import logsumexp, wrightomega
from experiments import run_r_graph_divergence_probe as probe


CONFIG = {"quadratic": 0., "skl": .3}


def row_solution(logq, teacher):
    """Solve log(r/q)-teacher/r+t=0 with sum(r)=1, independently by row."""
    mask = teacher > 0
    logs = np.zeros_like(teacher)
    logs[mask] = np.log(teacher[mask])
    low = np.zeros(len(logq))
    high = teacher.sum(1)
    t = .5 * high
    def probability(t):
        L = logs + t[:, None] - logq
        active = mask & (L > -35.)
        omega = np.zeros_like(L)
        omega[active] = wrightomega(L[active])
        r = np.exp(logq - t[:, None])
        r[active] = teacher[active] / omega[active]
        return r, omega
    maximum_mass_error = 0.
    for _ in range(25):
        r, omega = probability(t)
        mass = r.sum(1)
        done = abs(mass - 1.) < 2e-13
        if done.all():
            break
        low = np.where((mass > 1.) & ~done, t, low)
        high = np.where((mass < 1.) & ~done, t, high)
        slope = -(r / (1. + omega)).sum(1)
        trial = t - (mass - 1.) / slope
        trial = np.where((trial > low) & (trial < high), trial, .5 * (low + high))
        t = np.where(done, t, trial)
    r, _ = probability(t)
    maximum_mass_error = float(abs(r.sum(1)-1.).max())
    assert maximum_mass_error < 1e-9, maximum_mass_error
    return r / r.sum(1, keepdims=True)


def candidate(logr, logp, ops):
    adjacency, degree, lap, negative = ops
    r = np.exp(logr)
    coefficient = probe.ANCHOR / len(r) + .15 * degree[:, None]
    logits = (probe.ANCHOR / len(r) * logp + .15 * (adjacency @ logr)
              - negative @ r) / coefficient
    logits -= logsumexp(logits, axis=1, keepdims=True)
    teacher = .15 * (adjacency @ r) / coefficient
    return row_solution(logits, teacher)


def solve(trace, tolerance=1e-5, max_steps=2000, initial=None):
    started = time.perf_counter()
    logp = np.asarray(trace["logp"], dtype=np.float64)
    ops = probe.operators(trace)
    n = len(logp)
    def objective(ll):
        return probe.objective(ll.ravel(), logp, ops, CONFIG)[0] / n
    before = objective(logp)
    if initial is None:
        logr = np.maximum(logp, np.log(1e-6))
    else:
        logr = np.log(np.maximum(initial, 1e-300))
    logr -= logsumexp(logr, axis=1, keepdims=True)
    value = objective(logr)
    evaluations = 2
    iterations = 0
    for iteration in range(max_steps):
        r = np.exp(logr)
        proposed = candidate(logr, logp, ops)
        residual = float(abs(proposed-r).max())
        if residual <= tolerance:
            break
        step = 1.
        for _ in range(45):
            trial = (1.-step)*r + step*proposed
            ll = np.log(np.maximum(trial, 1e-300))
            ll -= logsumexp(ll, axis=1, keepdims=True)
            vv = objective(ll)
            evaluations += 1
            if vv <= value + 5e-15:
                break
            step *= .5
        else:
            break
        logr, value = ll, vv
        iterations = iteration+1
    r = np.exp(logr)
    residual = float(abs(candidate(logr, logp, ops)-r).max())
    fallback = None
    if residual > tolerance and tolerance == 1e-5:
        # Preserve the established solver as a label-free recovery route.
        r, logr, fallback = probe.solve(trace, CONFIG)
        value = objective(logr)
        residual = float(abs(candidate(logr, logp, ops)-r).max())
    if value > before:
        logr = logp.copy()
        r = np.exp(logr)
        value = before
        residual = float(abs(candidate(logr, logp, ops)-r).max())
    assert np.isfinite(r).all() and value <= before + 1e-9
    assert abs(r.sum(1)-1.).max() < 1e-10
    _, gradient, terms = probe.objective(logr.ravel(), logp, ops, CONFIG)
    stats = {"objective_before": before, "objective_after": value, **terms,
        "iterations": iterations, "evaluations": evaluations,
        "residual": residual, "converged": residual <= tolerance,
        "max_scaled_logit_gradient": float(abs(gradient).max()),
        "mean_l1_change": float(abs(r-np.exp(logp)).sum(1).mean()),
        "argmax_changes": int((r.argmax(1) != logp.argmax(1)).sum()),
        "accepted": True, "fallback": fallback,
        "seconds": time.perf_counter()-started}
    return r, stats
