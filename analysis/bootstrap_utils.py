#!/usr/bin/env python3
"""Shared bootstrap utilities for analysis scripts."""

import numpy as np

N_BOOTSTRAP = 10_000
CI_ALPHA = 0.05
RANDOM_SEED = 42


def bootstrap_mean(scores, n=N_BOOTSTRAP, seed=RANDOM_SEED):
    """Resample scores (with replacement) n times; return array of bootstrap means."""
    rng = np.random.default_rng(seed)
    scores = np.asarray(scores)
    k = len(scores)
    idx = rng.integers(0, k, size=(n, k))
    return scores[idx].mean(axis=1)


def percentile_ci(boot, alpha=CI_ALPHA):
    """Percentile bootstrap CI."""
    return float(np.percentile(boot, 100 * alpha / 2)), float(np.percentile(boot, 100 * (1 - alpha / 2)))


def two_sided_pvalue(diff_boot):
    """Proportion-based two-sided p-value."""
    p_neg = float(np.mean(diff_boot <= 0))
    p_pos = float(np.mean(diff_boot >= 0))
    return float(2 * min(p_neg, p_pos))


def sig_stars(p):
    """Return significance stars for a p-value."""
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    return "ns"
