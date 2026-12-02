import numpy as np
from src.evaluation.stats import dm_test, block_bootstrap_ci, holm


def test_dm_detects_a_real_difference():
    rng = np.random.default_rng(0)
    d = rng.normal(-0.01, 0.05, 3000)
    stat, p = dm_test(d)
    assert stat < 0 and p < 0.01


def test_dm_no_difference():
    rng = np.random.default_rng(1)
    _, p = dm_test(rng.normal(0, 0.05, 3000))
    assert p > 0.05


def test_bootstrap_interval_brackets_the_mean_and_excludes_zero():
    rng = np.random.default_rng(2)
    d = rng.normal(0.02, 0.05, 2000)
    lo, hi = block_bootstrap_ci(d, n_boot=500)
    assert lo < d.mean() < hi and lo > 0


def test_holm():
    adj = holm([0.01, 0.04, 0.03])
    assert np.allclose(adj, [0.03, 0.06, 0.06])
