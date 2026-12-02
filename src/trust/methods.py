"""Trust methods. Each keeps one number per agent and updates in O(N) per match."""
import numpy as np


class EqualWeights:
    name = "equal"

    def __init__(self, n_agents):
        self.n = n_agents

    def weights(self):
        return np.ones(self.n) / self.n

    def update(self, losses):
        pass


class Hedge:
    """Multiplicative weights: w_i is proportional to exp(-eta * cumulative loss_i)."""
    name = "hedge"

    def __init__(self, n_agents, eta=1.0):
        self.eta = eta
        self.cum = np.zeros(n_agents)

    def weights(self):
        z = -self.eta * (self.cum - self.cum.min())     # shift for numerical safety
        w = np.exp(z)
        return w / w.sum()

    def update(self, losses):
        self.cum += losses


class DiscountedHedge(Hedge):
    """Hedge with forgetting: old losses fade by gamma each match, so trust can recover or drop fast."""
    name = "discounted_hedge"

    def __init__(self, n_agents, eta=1.0, gamma=0.99):
        super().__init__(n_agents, eta)
        self.gamma = gamma

    def update(self, losses):
        self.cum = self.gamma * self.cum + losses


class BetaReputation:
    """Reputation from counts of good and bad rounds (Josang & Ismail's Beta reputation).
    A round is "good" for an agent if its RPS is at or below the median of the valid agents that round.
    Old counts fade by gamma. Trust = expected value of Beta(good + 1, bad + 1). O(N) per match."""
    name = "beta"

    def __init__(self, n_agents, gamma=0.99, power=10.0):
        self.good = np.zeros(n_agents)
        self.bad = np.zeros(n_agents)
        self.gamma, self.power = gamma, power

    def weights(self):
        trust = (self.good + 1) / (self.good + self.bad + 2)
        w = trust ** self.power                    # sharpen so low-trust agents fade
        return w / w.sum()

    def update(self, losses):
        ok = losses <= np.median(losses)
        self.good = self.gamma * self.good + ok
        self.bad = self.gamma * self.bad + ~ok


class KrumStyle:
    """Multi-Krum (Blanchard et al., 2017): each round, score every agent by the summed squared
    distance to its n - f - 2 nearest other forecasts, then average the m lowest-scoring agents.
    It trusts agreement, not past accuracy, and compares every pair: O(N^2) per match."""
    name = "krum"

    def __init__(self, n_agents, f=1, m=None):
        self.n, self.f = n_agents, f
        self.m = m if m is not None else max(1, n_agents - f)
        self.current = np.ones(n_agents) / n_agents

    def see(self, forecasts, valid):
        x = np.nan_to_num(forecasts)
        d = ((x[:, None, :] - x[None, :, :]) ** 2).sum(-1)       # all pairs: N x N
        d[~valid, :] = np.inf
        d[:, ~valid] = np.inf
        np.fill_diagonal(d, np.inf)
        k = max(1, self.n - self.f - 2)
        score = np.sort(d, axis=1)[:, :k].sum(1)
        chosen = np.argsort(score)[:self.m]
        w = np.zeros(self.n)
        w[chosen] = 1.0
        self.current = w / w.sum()

    def weights(self):
        return self.current

    def update(self, losses):
        pass
