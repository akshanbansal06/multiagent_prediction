"""Are the differences between trust methods real? Diebold-Mariano tests and block-bootstrap
intervals on per-match RPS, held-out seasons, with Holm correction across all comparisons.
Composite uses the settings run_compare chose on the training seasons (eta=400, no extra signals)."""
import numpy as np
import pandas as pd
from src.faults.faults import FAULTS
from src.trust.methods import EqualWeights, Hedge, DiscountedHedge
from src.trust.composite import Composite
from src.trust.aggregator import run_trust
from src.evaluation.metrics import rps_batch
from src.evaluation.stats import dm_test, block_bootstrap_ci, holm

TRAIN = {"1516", "1617", "1718", "1819"}
AGENTS = ["naive", "elo", "logreg", "xgb", "dixon_coles"]
FAULTY = AGENTS.index("elo")
df = pd.read_csv("data/forecasts.csv", dtype={"season": str})
held = ~df["season"].isin(TRAIN).to_numpy()
y = df["outcome"].to_numpy()
honest = np.stack([df[[f"{a}_H", f"{a}_D", f"{a}_A"]].to_numpy() for a in AGENTS], axis=1)
SLEEP = int(np.argmax(held)) + 1000

METHODS = {
    "Equal": lambda: EqualWeights(5),
    "Hedge": lambda: Hedge(5, eta=3.0),
    "Disc. Hedge": lambda: DiscountedHedge(5, eta=3.0, gamma=0.995),
    "Composite": lambda: Composite(5, 400, 0.0, 0.0),
}


def scenario(name):
    f = honest.copy()
    if name != "none":
        p, rng = f[:, FAULTY], np.random.default_rng(0)
        f[:, FAULTY] = FAULTS[name](p, rng, start=SLEEP) if name == "sleeper" else FAULTS[name](p, rng)
    return f


rows = []
for s in ["none"] + list(FAULTS):
    f = scenario(s)
    loss = {m: rps_batch(run_trust(f, y, make())[0], y)[held] for m, make in METHODS.items()}
    loss["Best single (Dixon-Coles)"] = rps_batch(honest[:, AGENTS.index("dixon_coles")], y)[held]
    for other in ["Equal", "Hedge", "Disc. Hedge", "Best single (Dixon-Coles)"]:
        d = loss["Composite"] - loss[other]                 # negative = Composite better
        stat, p = dm_test(d)
        lo, hi = block_bootstrap_ci(d)
        rows.append({"fault": s, "vs": other, "diff": d.mean(), "lo": lo, "hi": hi, "p": p})

out = pd.DataFrame(rows)
out["p_holm"] = holm(out["p"])
out["verdict"] = np.where(out["p_holm"] < 0.05,
                          np.where(out["diff"] < 0, "Composite better", "Composite worse"), "no clear difference")
print("Composite minus other method, held-out RPS per match (negative = Composite better)")
print("95% block-bootstrap interval; Diebold-Mariano p-value, Holm-corrected over all", len(out), "tests\n")
for _, r in out.iterrows():
    print(f"{r['fault']:<14}{'vs ' + r['vs']:<30}{r['diff']:+.5f}  [{r['lo']:+.5f}, {r['hi']:+.5f}]"
          f"  p={r['p_holm']:.3f}  {r['verdict']}")
out.to_csv("results/significance.csv", index=False)
print("\nSaved to results/significance.csv")
