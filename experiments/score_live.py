"""Score locked-in live forecasts against results that have since been played."""
import glob
import numpy as np
import pandas as pd
from src.evaluation.metrics import rps_batch

res = pd.read_csv("data/live/E0_2627.csv").dropna(subset=["FTR"])
res["date"] = pd.to_datetime(res["Date"], dayfirst=True).dt.date.astype(str)
res["outcome"] = res["FTR"].map({"H": 0, "D": 1, "A": 2})
odds = res[["B365H", "B365D", "B365A"]].to_numpy(float)
res[["book_H", "book_D", "book_A"]] = (1 / odds) / (1 / odds).sum(axis=1, keepdims=True)
res = res.rename(columns={"HomeTeam": "home", "AwayTeam": "away"})

files = sorted(glob.glob("forecasts_live/forecasts_*.csv"))
if not files:
    raise SystemExit("No forecasts in forecasts_live/ yet.")
fc = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
fc["date"] = fc["date"].astype(str)
fc = fc.sort_values("created_utc").drop_duplicates(["date", "home", "away"], keep="first")  # earliest lock-in counts
m = fc.merge(res[["date", "home", "away", "outcome", "book_H", "book_D", "book_A"]], on=["date", "home", "away"])
print(f"{len(fc)} matches forecast, {len(m)} played so far.\n")
if m.empty:
    raise SystemExit("Nothing to score yet.")
y = m["outcome"].to_numpy()
names = ["comb", "naive", "elo", "logreg", "xgb", "dixon_coles", "book"]
label = {"comb": "Combined (composite)", "book": "Bookmaker"}
print(f"{'Forecaster':<22}{'Live RPS':>10}")
for n in names:
    cols = [f"{n}_H", f"{n}_D", f"{n}_A"]
    if all(c in m for c in cols):
        print(f"{label.get(n, n):<22}{rps_batch(m[cols].to_numpy(), y).mean():>10.4f}")
print(f"\nBased on {len(m)} matches: too few to separate close forecasters; use as a check on the backtest.")
