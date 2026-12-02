"""How does each trust method's cost grow with the number of agents N?
Makes N agents by copying the 5 real agents with small random changes, then times the trust
step only (weights + update) over 300 matches, several repeats, and takes the fastest."""
import time
import numpy as np
import pandas as pd
from src.trust.methods import EqualWeights, Hedge, DiscountedHedge, BetaReputation, KrumStyle
from src.trust.composite import Composite
from src.evaluation.metrics import rps_batch

AGENTS = ["naive", "elo", "logreg", "xgb", "dixon_coles"]
df = pd.read_csv("data/forecasts.csv", dtype={"season": str})
T = 300
y = df["outcome"].to_numpy()[-T:]
base = np.stack([df[[f"{a}_H", f"{a}_D", f"{a}_A"]].to_numpy()[-T:] for a in AGENTS], axis=1)

METHODS = {
    "Equal": lambda n: EqualWeights(n),
    "Hedge": lambda n: Hedge(n, eta=3.0),
    "Disc. Hedge": lambda n: DiscountedHedge(n, eta=3.0, gamma=0.995),
    "Beta": lambda n: BetaReputation(n),
    "Composite": lambda n: Composite(n, 400, 0.0, 0.0),
    "Krum-style": lambda n: KrumStyle(n, f=max(1, n // 5)),
}
SIZES = [5, 10, 25, 50, 100, 200, 400]


def make_agents(n, seed=0):
    rng = np.random.default_rng(seed)
    f = base[:, rng.integers(0, len(AGENTS), n)] + rng.normal(0, 0.02, (T, n, 3))
    f = np.clip(f, 1e-4, None)
    return f / f.sum(-1, keepdims=True)


def time_method(make, f, losses, repeats=3):
    best = np.inf
    valid = np.ones(f.shape[1], bool)
    for _ in range(repeats):
        m = make(f.shape[1])
        t0 = time.perf_counter()
        for t in range(T):
            if hasattr(m, "see"):
                m.see(f[t], valid)
            m.weights()
            m.update(losses[t])
            if hasattr(m, "observe"):
                m.observe(f[t], valid, y[t])
        best = min(best, time.perf_counter() - t0)
    return best / T * 1e6                                   # microseconds per match


rows = []
for n in SIZES:
    f = make_agents(n)
    losses = np.stack([rps_batch(f[t], np.full(n, y[t])) for t in range(T)])
    rows.append({"N": n, **{m: time_method(make, f, losses) for m, make in METHODS.items()}})
    print(f"N={n} done")

out = pd.DataFrame(rows).set_index("N")
out.to_csv("results/cost_scaling.csv")
print("\nTime per match for the trust step, microseconds (lower is better)")
print(out.round(1).to_string())

# growth rate: slope of log(time) against log(N) over the larger sizes. ~1 means linear, ~2 quadratic
big = out.index >= 50
print("\nGrowth exponent (1 = linear O(N), 2 = quadratic O(N^2)):")
for m in METHODS:
    slope = np.polyfit(np.log(out.index[big]), np.log(out.loc[big, m]), 1)[0]
    print(f"  {m:<12} {slope:.2f}")
print("\nSaved to results/cost_scaling.csv")
