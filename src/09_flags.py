"""Flag unusual changes in state GLP-1 prescriptions, with the most likely reason.

Two kinds of flag:
  expected  the forecast predicts a much bigger move than the state's usual swings
            (made before the quarter is published; this is the early warning)
  surprise  a published quarter landed far outside the forecast's range
            (something happened that the model didn't know about)

Uses the best model's one-quarter-ahead forecasts from the test period, plus the live
forecasts. Reads data/clean/glp1.db (run src/08_model.py first). Writes data/clean/flags.csv
and a flags table in the database.
"""
import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd

DB = Path("data/clean/glp1.db")
MIN_RX = 2000            # ignore small states: a few hidden counts can swing them a lot
EXPECTED_MIN = 0.25      # expected flag: forecast change of at least 25% ...
SWING_TIMES = 2          # ... and at least twice the state's usual quarter-to-quarter swing
SURPRISE_RANGE = (0.025, 0.975)   # surprise flag: actual outside the range holding 95% of past errors
SURPRISE_MIN = 0.20      # ... and at least 20% away from the forecast
REBOUND = 0.25           # a 25%+ move the quarter before, in the other direction, suggests a reporting blip


def qnum(label):
    return int(label[:4]) * 4 + int(label[-1]) - 1


con = sqlite3.connect(DB)
scores = pd.read_sql("SELECT * FROM model_scores WHERE rows = 'all'", con)
best = scores.set_index("model")["WAPE_%"].idxmin()
fc = pd.read_sql("SELECT * FROM forecasts WHERE model = ?", con, params=[best])
state = pd.read_sql("SELECT state, year, quarter, prescriptions FROM state_rates", con)
supp = pd.read_sql("SELECT state, origin, share_suppressed FROM model_data", con).drop_duplicates()
events = pd.read_sql("SELECT * FROM coverage_events WHERE state IS NOT NULL", con)

state["k"] = (state["year"] - 2020) * 4 + state["quarter"] - 1
state = state.sort_values(["state", "k"])
state["growth"] = np.log(state["prescriptions"]).groupby(state["state"]).diff()
# Usual swing: median size of the state's last 8 quarterly changes (known at that point)
state["usual_swing"] = (state.groupby("state")["growth"]
                        .transform(lambda g: g.abs().rolling(8, min_periods=4).median()))
growth = state.set_index(["state", "k"])["growth"]
swing = state.set_index(["state", "k"])["usual_swing"]
events["k"] = events["effective_date"].map(lambda d: (int(d[:4]) - 2020) * 4 + (int(d[5:7]) - 1) // 3)

fc["k_origin"] = fc["origin"].map(qnum) - 2020 * 4
fc["k_target"] = fc["target_quarter"].map(qnum) - 2020 * 4
fc = fc.merge(supp, on=["state", "origin"], how="left")
LAST_PUBLISHED = int(state["k"].max())


def reasons(row, kind):
    """Plain-language reasons, most specific first, and a source link if there is one."""
    out, source = [], ""
    ev = events[(events["state"] == row["state"]) & (events["k"] >= row["k_origin"] - 1)
                & (events["k"] <= row["k_target"])]           # recent changes still have effects
    for _, e in ev.sort_values("effective_date", ascending=False).iterrows():   # newest first
        when = "Coverage" if e["k"] > row["k_origin"] else "Recent coverage"
        out.append(f"{when} {e['change']} on {e['effective_date']}: {e['details']}")
        source = source or e["source_url"]
    before = growth.get((row["state"], row["k_origin"]), np.nan)
    if kind == "surprise":
        moved = np.log(row["rx_target"] / row["pred_rx"])
        if abs(before) >= REBOUND and np.sign(before) != np.sign(moved):
            out.append(f"Bounced back after a {(np.exp(before) - 1) * 100:+.0f}% change the quarter before; "
                       "possibly late or corrected reporting")
        if row["k_target"] == LAST_PUBLISHED:
            out.append("Latest published quarter; states sometimes report late and figures can be revised")
    if kind == "expected" and not ev.size and abs(before) >= np.log(1 + EXPECTED_MIN) \
            and np.sign(before) == np.sign(row["pred_growth"]):
        out.append(f"Continues recent fast change ({(np.exp(before) - 1) * 100:+.0f}% last quarter)")
    if row.get("share_suppressed", 0) >= 0.4:
        out.append("Many counts are hidden for privacy, so the state's figures are less reliable")
    return "; ".join(out) or "No known cause", source


flags = []

# ---------- Expected changes (the early warning) ----------
for _, r in fc[(fc["horizon"] == 1) | fc["live"].astype(bool)].iterrows():
    usual = swing.get((r["state"], r["k_origin"]), np.nan)
    if r["rx_origin"] < MIN_RX or abs(r["pred_growth"]) < np.log(1 + EXPECTED_MIN):
        continue
    if not np.isnan(usual) and abs(r["pred_growth"]) < SWING_TIMES * usual * r["horizon"]:
        continue
    why, src = reasons(r, "expected")
    flags.append({**r[["state", "origin", "target_quarter", "horizon", "live", "rx_origin", "pred_rx",
                       "pred_rx_low", "pred_rx_high", "rx_target"]].to_dict(),
                  "flag": "expected", "change_pct": (np.exp(r["pred_growth"]) - 1) * 100,
                  "expected_change_pct": (np.exp(r["pred_growth"]) - 1) * 100,
                  "reason": why, "source_url": src})

# ---------- Surprises (once a quarter is published) ----------
tested = fc[~fc["live"].astype(bool) & (fc["horizon"] == 1)].sort_values("k_target")
for k_t, now in tested.groupby("k_target"):
    past = tested.loc[tested["k_target"] < k_t, "log_error"]
    if len(past) < 50:
        continue
    lo, hi = past.quantile(SURPRISE_RANGE)
    for _, r in now.iterrows():
        off = r["log_error"]                  # + means more prescriptions than forecast
        if r["rx_origin"] < MIN_RX or lo <= off <= hi or abs(off) < np.log(1 + SURPRISE_MIN):
            continue
        why, src = reasons(r, "surprise")
        flags.append({**r[["state", "origin", "target_quarter", "horizon", "live", "rx_origin", "pred_rx",
                           "rx_target"]].to_dict(),
                      "pred_rx_low": r["pred_rx"] * np.exp(lo), "pred_rx_high": r["pred_rx"] * np.exp(hi),
                      "flag": "surprise", "change_pct": (r["rx_target"] / r["rx_origin"] - 1) * 100,
                      "expected_change_pct": (np.exp(r["pred_growth"]) - 1) * 100,
                      "reason": why, "source_url": src})

flags = pd.DataFrame(flags).sort_values(["target_quarter", "flag", "change_pct"]).reset_index(drop=True)
flags["model"] = best
flags.to_csv("data/clean/flags.csv", index=False)
flags.to_sql("flags", con, if_exists="replace", index=False)
con.close()

print(f"{len(flags)} flags from {best}\n")
print("Flags per quarter:")
print(flags.pivot_table(index="target_quarter", columns="flag", values="state", aggfunc="count", fill_value=0)
      .to_string(), "\n")
show = flags.assign(expected=flags["expected_change_pct"].round(0).astype(int).astype(str) + "%",
                    actual=flags["change_pct"].where(flags["flag"] == "surprise").round(0)
                    .map(lambda x: "" if np.isnan(x) else f"{x:.0f}%"),
                    reason=flags["reason"].str.slice(0, 80))
print(show[["target_quarter", "flag", "state", "expected", "actual", "reason"]].to_string(index=False))
