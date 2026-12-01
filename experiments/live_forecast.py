"""Weekly live forecasts for 2026-27 matches that have NOT been played yet.

1. Replays every played match (11 past seasons + 2026-27 so far) through the agents and the
   composite trust method, in date order, exactly as in the backtest.
2. Forecasts each fixture in data/fixtures.csv: every agent's forecast, the trust weights,
   the combined forecast and the explanation.
3. Saves them to forecasts_live/ with a timestamp and a fingerprint (SHA-256) so they can be
   locked in before kickoff.

The 2026-27 file lives in data/live/, NOT data/raw/, so the backtest results stay unchanged."""
import datetime as dt
import hashlib
import pathlib
import sys
import numpy as np
import pandas as pd
from src.data.loader import load_matches
from src.data.feed import walk_forward
from src.trust.composite import Composite
from src.trust.validation import is_valid
from src.evaluation.metrics import rps_batch
from src.agents.naive import NaiveAgent
from src.agents.elo import EloAgent
from src.agents.logreg_agent import LogRegAgent
from src.agents.xgb_agent import XGBAgent
from src.agents.dixon_coles import DixonColesAgent

AGENTS = {"naive": NaiveAgent(), "elo": EloAgent(k=30, home_adv=50, cut=0.5, carryover=0.9),
          "logreg": LogRegAgent(), "xgb": XGBAgent(), "dixon_coles": DixonColesAgent(xi=0.003)}
SEASON = "2627"
CURRENT = pathlib.Path("data/live/E0_2627.csv")
FIXTURES = pathlib.Path("data/fixtures.csv")
OUT_DIR = pathlib.Path("forecasts_live")
NAMES = list(AGENTS)


def load_current(start_id):
    d = pd.read_csv(CURRENT).dropna(subset=["FTR"])     # played matches only
    d = d.rename(columns={"Date": "date", "HomeTeam": "home", "AwayTeam": "away",
                          "FTHG": "home_goals", "FTAG": "away_goals"})
    d["date"] = pd.to_datetime(d["date"], dayfirst=True)
    d["season"] = SEASON
    d["outcome"] = d["FTR"].map({"H": 0, "D": 1, "A": 2})
    d = d.sort_values("date", kind="stable").reset_index(drop=True)
    d["match_id"] = range(start_id, start_id + len(d))
    return d


hist = load_matches()
cur = load_current(int(hist["match_id"].max()) + 1)
matches = pd.concat([hist, cur[[c for c in hist.columns if c in cur.columns]]], ignore_index=True)
print(f"Catching up on {len(hist)} past matches and {len(cur)} played 2026-27 matches ...")

# ---- 1. catch up: same walk-forward loop as the backtest ----
trust = Composite(len(NAMES), eta=400, lam_cal=0.0, lam_shock=0.0)   # tuned on 2015-16 to 2018-19
for match, result in walk_forward(matches):
    f = np.array([AGENTS[n].predict(match) for n in NAMES], float)
    valid = np.array([is_valid(p) for p in f])
    losses = np.full(len(NAMES), 1.0)
    losses[valid] = rps_batch(f[valid], np.full(valid.sum(), result["outcome"]))
    trust.update(losses)
    trust.observe(f, valid, result["outcome"])
    for n in NAMES:
        AGENTS[n].update(match, result)

# ---- 2. forecast the fixtures ----
fx = pd.read_csv(FIXTURES)
known = set(matches["home"]) | set(matches["away"])
unknown = sorted((set(fx["home"]) | set(fx["away"])) - known)
if unknown:
    sys.exit(f"Unknown team names {unknown}. Use football-data spellings, e.g. {sorted(known)[:8]}")

now = dt.datetime.now(dt.timezone.utc)
w_all = trust.weights()
print(f"\nTrust weights now: " + ", ".join(f"{n} {w:.2f}" for n, w in zip(NAMES, w_all)))
print(trust.explain(NAMES))
rows = []
for i, r in fx.iterrows():
    match = {"match_id": 10_000_000 + i, "date": pd.to_datetime(r["date"], dayfirst=True),
             "season": SEASON, "home": r["home"], "away": r["away"]}
    f = np.array([AGENTS[n].predict(match) for n in NAMES], float)
    valid = np.array([is_valid(p) for p in f])
    w = w_all * valid
    w = w / w.sum()
    comb = w @ np.nan_to_num(f)
    print(f"\n{match['date']:%a %d %b}  {r['home']} vs {r['away']}")
    print(f"  Combined: home {comb[0]:.2f}  draw {comb[1]:.2f}  away {comb[2]:.2f}")
    row = {"created_utc": now.isoformat(timespec="seconds"), "date": match["date"].date(),
           "home": r["home"], "away": r["away"],
           "comb_H": comb[0], "comb_D": comb[1], "comb_A": comb[2]}
    for j, n in enumerate(NAMES):
        row.update({f"{n}_H": f[j, 0], f"{n}_D": f[j, 1], f"{n}_A": f[j, 2], f"w_{n}": w[j]})
    rows.append(row)

OUT_DIR.mkdir(exist_ok=True)
path = OUT_DIR / f"forecasts_{now:%Y-%m-%d_%H%M}.csv"
pd.DataFrame(rows).to_csv(path, index=False, float_format="%.4f")
digest = hashlib.sha256(path.read_bytes()).hexdigest()
print(f"\nSaved {len(rows)} forecasts to {path}")
print(f"Fingerprint (SHA-256): {digest}")
print("Lock in BEFORE kickoff: git add, commit and push this file, and email it to your supervisor.")
