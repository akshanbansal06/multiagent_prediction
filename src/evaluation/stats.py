"""Significance tests for comparing two forecasters on the same matches.
d is the per-match loss difference (A minus B): negative mean means A has lower error."""
import numpy as np
from scipy.stats import norm


def dm_test(d, lag=None):
    """Diebold-Mariano test with a Newey-West variance, which allows nearby matches to be related.
    Returns (statistic, two-sided p-value)."""
    d = np.asarray(d, float)
    n = len(d)
    lag = int(np.floor(n ** (1 / 3))) if lag is None else lag
    e = d - d.mean()
    var = e @ e / n
    for k in range(1, lag + 1):
        var += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n
    if var <= 0:
        return 0.0, 1.0
    stat = d.mean() / np.sqrt(var / n)
    return float(stat), float(2 * norm.sf(abs(stat)))


def block_bootstrap_ci(d, block=40, n_boot=2000, alpha=0.05, seed=0):
    """Moving-block bootstrap confidence interval for the mean of d."""
    d = np.asarray(d, float)
    n = len(d)
    rng = np.random.default_rng(seed)
    starts = np.arange(n - block + 1)
    k = int(np.ceil(n / block))
    means = np.empty(n_boot)
    for b in range(n_boot):
        idx = (rng.choice(starts, k)[:, None] + np.arange(block)).ravel()[:n]
        means[b] = d[idx].mean()
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def holm(pvals):
    """Holm-Bonferroni adjusted p-values (same order as given)."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj
