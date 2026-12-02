"""Colluding agents: keep the 5 honest agents and add k extra agents that all send the SAME bad
forecast. As k grows the colluders become the majority. Which trust methods hold up?
Two attacks: 'flipped' (home and away swapped, confidently wrong) and 'biased' (always favour home).
Krum-style is told the true number of attackers (f = k), capped where its theory allows (n > 2f + 2)."""
import numpy as np
import pandas as pd
from src.faults.faults import flipped, biased
from src.trust.methods import EqualWeights, Hedge, DiscountedHedge, BetaReputation, KrumStyle
from src.trust.composite import Composite
from src.trust.aggregator import run_trust
from src.evaluation.metrics import rps_batch

TRAIN = {"1516", "1617", "1718", "1819"}
AGENTS = ["naive", "elo", "logreg", "xgb", "dixon_coles"]
df = pd.read_csv("data/forecasts.csv", dtype={"season": str})
held = ~df["season"].isin(TRAIN).to_numpy()
y = df["outcome"].to_numpy()
honest = np.stack([df[[f"{a}_H", f"{a}_D", f"{a}_A"]].to_numpy() for a in AGENTS], axis=1)
source = honest[:, AGENTS.index("dixon_coles")]               # colluders copy the strongest agent...
ATTACKS = {"flipped": flipped(source), "biased": biased(source)}   # ...then corrupt it identically
KS = [0, 1, 2, 3, 5, 7, 10]


def methods(n, k):
    return {
        "Equal": EqualWeights(n),
        "Hedge": Hedge(n, eta=3.0),
        "Disc. Hedge": DiscountedHedge(n, eta=3.0, gamma=0.995),
        "Beta": BetaReputation(n),
        "Krum-style": KrumStyle(n, f=max(1, min(k, (n - 3) // 2))),
        "Composite": Composite(n, 400, 0.0, 0.0),
    }


for attack, bad in ATTACKS.items():
    rps_rows, w_rows = [], []
    for k in KS:
        f = np.concatenate([honest, np.repeat(bad[:, None, :], k, axis=1)], axis=1)
        n = f.shape[1]
        r_row, w_row = {"k": k}, {"k": k}
        for name, m in methods(n, k).items():
            c, w = run_trust(f, y, m)
            r_row[name] = rps_batch(c[held], y[held]).mean()
            w_row[name] = w[held][:, 5:].sum(1).mean() if k else 0.0
        rps_rows.append(r_row)
        w_rows.append(w_row)
    r = pd.DataFrame(rps_rows).set_index("k")
    w = pd.DataFrame(w_rows).set_index("k")
    r.to_csv(f"results/collusion_{attack}_rps.csv")
    w.to_csv(f"results/collusion_{attack}_weight.csv")
    print(f"\n=== Attack: {attack} colluders (k identical bad agents added to the 5 honest ones) ===")
    print("Held-out RPS of the combined forecast (lower is better):")
    print(r.round(4).to_string())
    print("\nTotal weight given to the colluders (lower is better):")
    print(w.round(3).to_string())
print(f"\nBest single honest agent: {rps_batch(source[held], y[held]).mean():.4f}")
print("Saved to results/collusion_*.csv")
