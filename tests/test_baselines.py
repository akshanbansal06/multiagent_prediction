import numpy as np
from src.trust.methods import BetaReputation, KrumStyle
from src.trust.aggregator import run_trust


def make(n=600, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 3, n)
    good = np.full((n, 3), 0.15); good[np.arange(n), y] = 0.7
    return y, good


def test_beta_drops_a_flipped_agent():
    y, good = make()
    f = np.stack([good, good.copy(), good[:, ::-1].copy()], 1)
    _, w = run_trust(f, y, BetaReputation(3))
    assert w[-1, 2] < 0.05


def test_krum_ignores_the_outlier():
    y, good = make()
    f = np.stack([good, good.copy(), good.copy(), good.copy(), good[:, ::-1].copy()], 1)
    _, w = run_trust(f, y, KrumStyle(5, f=1))
    assert (w[:, 4] == 0).all()


def test_krum_fooled_when_bad_agents_agree():
    # Krum trusts the majority: three identical wrong agents outvote two right ones
    y, good = make()
    bad = good[:, ::-1].copy()
    f = np.stack([good, good.copy(), bad, bad.copy(), bad.copy()], 1)
    _, w = run_trust(f, y, KrumStyle(5, f=1, m=2))
    assert w[-1, 2:].sum() > 0.99
