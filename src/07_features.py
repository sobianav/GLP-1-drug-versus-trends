"""Build the table the model learns from: one row per state, prediction point and horizon.

The situation the model copies: Medicaid has published prescriptions through quarter k
(the "origin"), and we want quarter k+1 or k+2, which aren't published yet.
Every input uses data from quarter k or earlier, with two exceptions that really are
known in advance: Google search interest (available right away) and announced
coverage changes.

Reads data/clean/glp1.db. Writes data/clean/model_data.csv and a model_data table in
the database. Run after src/04_database.py (rebuilding the database drops this table).
"""
import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd

DB = Path("data/clean/glp1.db")
HORIZONS = (1, 2)       # quarters past the last published one
N_LAGS = 4              # quarters of history each row needs
MIN_RX = 500            # skip rows where a quarter has fewer prescriptions (mostly suppressed)
OBESITY_BRANDS = ["WEGOVY", "ZEPBOUND", "SAXENDA"]

con = sqlite3.connect(DB)
state = pd.read_sql("SELECT * FROM state_rates", con)                 # 50 states + DC
by_drug = pd.read_sql("""SELECT u.state, u.year, u.quarter, u.drug, d.drug_group, u.prescriptions
                         FROM medicaid_utilization u JOIN drugs d USING (drug)""", con)
national = pd.read_sql("""SELECT year, quarter, SUM(prescriptions) AS prescriptions
                          FROM medicaid_national GROUP BY year, quarter""", con)
search = pd.read_sql("""SELECT year, quarter, SUM(interest) AS interest
                        FROM search_interest GROUP BY year, quarter""", con)
events = pd.read_sql("SELECT state, effective_date, change FROM coverage_events", con)


# Quarters as one running number (2020 Q1 = 0) to make "k - 1" and "k + h" simple
def qnum(year, quarter):
    return (year - 2020) * 4 + quarter - 1


def qlabel(k):
    return f"{2020 + k // 4} Q{k % 4 + 1}"


for df in (state, by_drug, national, search):
    df["k"] = qnum(df["year"], df["quarter"])
dates = pd.to_datetime(events["effective_date"])
events["k"] = qnum(dates.dt.year, dates.dt.quarter)

# Drug mix per state and quarter (shares of known prescriptions)
group_share = by_drug.pivot_table(index=["state", "k"], columns="drug_group",
                                  values="prescriptions", aggfunc="sum").fillna(0)
group_share = group_share.div(group_share.sum(axis=1), axis=0)
obesity_share = (by_drug[by_drug["drug"].isin(OBESITY_BRANDS)].groupby(["state", "k"])["prescriptions"].sum()
                 .div(by_drug.groupby(["state", "k"])["prescriptions"].sum()).fillna(0))

LAST_PUBLISHED = int(state["k"].max())
LAST_SEARCH = int(search["k"].max())


def features(state, group_share, obesity_share, national, search, events, k, h):
    """Inputs for every state, as known at origin k, for a target h quarters later."""
    past = state[state["k"].between(k - N_LAGS, k)].set_index(["state", "k"])
    rx = past["prescriptions"].unstack()                    # states x quarters k-4..k
    enr = past["medicaid_enrollment"].unstack()
    now = past.xs(k, level="k")
    nat = national.set_index("k")["prescriptions"]
    s = search.set_index("k")["interest"]
    shares = group_share.xs(k, level="k")
    window = events[(events["k"] > k) & (events["k"] <= k + h)]   # changes taking effect before the target

    out = pd.DataFrame(index=now.index)
    out["origin"], out["horizon"] = qlabel(k), h
    out["target_quarter"] = qlabel(k + h)
    out["target_q_of_year"] = (k + h) % 4 + 1                # seasonality
    out["rx_origin"] = rx[k]
    out["log_rx"] = np.log(rx[k])
    out["rx_per_1000"] = now["rx_per_1000"]
    out["growth_1q"] = np.log(rx[k] / rx[k - 1])            # last quarter's growth
    out["growth_prev_1q"] = np.log(rx[k - 1] / rx[k - 2])   # the quarter before that
    out["growth_1y"] = np.log(rx[k] / rx[k - 4])            # past year's growth
    out["enrollment_growth_1q"] = np.log(enr[k] / enr[k - 1])
    out["share_suppressed"] = now["n_suppressed"] / now["n_rows"]
    out["share_semaglutide"] = shares.get("semaglutide", 0)
    out["share_tirzepatide"] = shares.get("tirzepatide", 0)
    out["share_obesity_brands"] = obesity_share.xs(k, level="k").reindex(out.index).fillna(0)
    out["national_growth_1q"] = np.log(nat[k] / nat[k - 1])
    out["search_growth_1q"] = np.log(s[k] / s[k - 1])
    out["search_growth_ahead"] = np.log(s[k + h] / s[k])    # known in real time
    state_events = window[window["state"].notna()]
    out["coverage_cut_ahead"] = out.index.isin(
        state_events.loc[state_events["change"] == "dropped", "state"]).astype(int)
    # A restriction (e.g. Massachusetts moving adults from Wegovy to Zepbound) kept people covered
    out["coverage_restricted_ahead"] = out.index.isin(
        state_events.loc[state_events["change"] == "restricted", "state"]).astype(int)
    out["coverage_gain_ahead"] = out.index.isin(
        state_events.loc[state_events["change"].isin(["added", "reinstated", "expanded"]), "state"]).astype(int)
    out["national_coverage_change_ahead"] = int(window["state"].isna().any())
    # A change in the last two published quarters: tells the model a recent drop or jump is real,
    # not a reporting blip that will bounce back
    recent = events[(events["k"] >= k - 1) & (events["k"] <= k) & events["state"].notna()]
    out["coverage_cut_recent"] = out.index.isin(recent.loc[recent["change"] == "dropped", "state"]).astype(int)
    out["coverage_gain_recent"] = out.index.isin(
        recent.loc[recent["change"].isin(["added", "reinstated", "expanded"]), "state"]).astype(int)
    # Coverage rule: when weight-loss coverage ends, expect the weight-loss brands' share to disappear.
    # Stored as a log change (0 when no cut is coming), e.g. a 58% share -> log(1 - 0.58) = -0.87
    out["cut_rule_log_change"] = np.log(1 - out["share_obesity_brands"].clip(upper=0.95)) * out["coverage_cut_ahead"]
    return out.reset_index()


rows = []
for k in range(N_LAGS, LAST_PUBLISHED + 1):
    for h in HORIZONS:
        if k + h > LAST_SEARCH:
            continue
        rows.append(features(state, group_share, obesity_share, national, search, events, k, h))
data = pd.concat(rows, ignore_index=True)

# What the model should predict: growth from the last published quarter to the target
actual = state.set_index(["state", "k"])["prescriptions"]
k_origin = data["origin"].map(lambda q: qnum(int(q[:4]), int(q[-1])))
data["rx_target"] = [actual.get((s, k + h), np.nan) for s, k, h in zip(data["state"], k_origin, data["horizon"])]
data["target_log_growth"] = np.log(data["rx_target"] / data["rx_origin"])

# live = the real forecasts (target not published yet); usable = rows clean enough to train or test on
data["live"] = (k_origin + data["horizon"]) > LAST_PUBLISHED
history = state.set_index(["state", "k"])["prescriptions"].fillna(0)   # all suppressed = unknown, treat as too few
min_hist = pd.Series([min(history.get((s, k - j), 0) for j in range(N_LAGS + 1))
                      for s, k in zip(data["state"], k_origin)])
inputs = data.filter(like="growth").drop(columns="target_log_growth")
enough = (min_hist >= MIN_RX) & inputs.replace([np.inf, -np.inf], np.nan).notna().all(axis=1)
data["usable"] = enough & (data["live"] | (data["rx_target"] >= MIN_RX))


# ---------- Leakage check ----------
# Recompute a few origins after scrambling everything the model must not see.
# The inputs must not change; if they do, something reads the future.
rng = np.random.default_rng(0)
for k in [N_LAGS, 12, LAST_PUBLISHED - 2]:
    for h in HORIZONS:
        fake_state, fake_nat, fake_search = (df.astype({c: float for c in df.columns if c != "k" and
                                                        df[c].dtype.kind in "iu"}) for df in (state, national, search))
        for df, col, cutoff in [(fake_state, "prescriptions", k), (fake_state, "medicaid_enrollment", k),
                                (fake_state, "rx_per_1000", k), (fake_nat, "prescriptions", k),
                                (fake_search, "interest", k + h)]:     # search is allowed up to the target
            future = df["k"] > cutoff
            df.loc[future, col] = rng.uniform(1, 1e6, future.sum())
        fake_shares = group_share.copy()
        fake_shares.loc[fake_shares.index.get_level_values("k") > k] = rng.uniform(size=1)
        fake_obesity = obesity_share.copy()
        fake_obesity.loc[fake_obesity.index.get_level_values("k") > k] = rng.uniform()
        a = features(state, group_share, obesity_share, national, search, events, k, h)
        b = features(fake_state, fake_shares, fake_obesity, fake_nat, fake_search, events, k, h)
        pd.testing.assert_frame_equal(a, b, check_dtype=False)   # values must match exactly
print("leakage check passed: no input changes when future data is scrambled")

data.to_csv("data/clean/model_data.csv", index=False)
data.to_sql("model_data", con, if_exists="replace", index=False)
con.close()

print(f"\n{len(data)} rows: {data['state'].nunique()} states, origins {data['origin'].iloc[0]} to "
      f"{data['origin'].iloc[-1]}, horizons {HORIZONS}")
print(f"usable for training/testing: {(data['usable'] & ~data['live']).sum()}   "
      f"live forecasts: {data['live'].sum()} ({', '.join(sorted(data.loc[data['live'], 'target_quarter'].unique()))})")
left_out = data[~data["usable"]].groupby("state").size()
print(f"left out (too few prescriptions): {left_out.sum()} rows: "
      + ", ".join(f"{s} {n}" for s, n in left_out.items()))
