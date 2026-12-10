"""Train and test the state forecasts, then make the live forecasts.

Testing copies real use: for each test quarter, train only on outcomes that were
already published at that point, then predict every state 1 and 2 quarters ahead.

Reads the model_data table (src/07_features.py). Writes:
  data/clean/forecasts.csv    every test prediction and the live forecasts, with ranges
  data/clean/model_scores.csv the accuracy table
and the same two as tables in data/clean/glp1.db.
"""
import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DB = Path("data/clean/glp1.db")
FIRST_TEST_TARGET = "2024 Q1"           # test on every target quarter from here on
RANGE = (0.10, 0.90)                    # forecast range: 80% of past test errors fall inside

SEARCH = ["search_growth_1q", "search_growth_ahead"]
FEATURES = [
    "horizon", "log_rx", "rx_per_1000", "growth_1q", "growth_prev_1q", "growth_1y",
    "enrollment_growth_1q", "share_suppressed", "share_semaglutide", "share_tirzepatide",
    "share_obesity_brands", "national_growth_1q", *SEARCH,
    "coverage_cut_ahead", "coverage_restricted_ahead", "coverage_gain_ahead", "national_coverage_change_ahead",
    "cut_rule_log_change", "coverage_cut_recent", "coverage_gain_recent",
] + [f"target_q{q}" for q in (2, 3, 4)]   # season, as yes/no columns (Q1 is the reference)


def ridge():
    return make_pipeline(StandardScaler(), Ridge(alpha=10.0))


def boosting():
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_depth=3,
                                         min_samples_leaf=20, l2_regularization=1.0, random_state=0)


# name -> (model, inputs); None = a baseline with a fixed rule
MODELS = {
    "Last published value": (None, None),
    "Past year's trend": (None, None),
    "Last value + coverage rule": (None, None),
    "Ridge regression": (ridge, FEATURES),
    "Ridge regression, no search": (ridge, [f for f in FEATURES if f not in SEARCH]),
    "Gradient boosting": (boosting, FEATURES),
    "Gradient boosting, no search": (boosting, [f for f in FEATURES if f not in SEARCH]),
}


def qnum(label):
    return int(label[:4]) * 4 + int(label[-1]) - 1


con = sqlite3.connect(DB)
data = pd.read_sql("SELECT * FROM model_data WHERE usable = 1", con)
for q in (2, 3, 4):
    data[f"target_q{q}"] = (data["target_q_of_year"] == q).astype(int)
data["k_origin"], data["k_target"] = data["origin"].map(qnum), data["target_quarter"].map(qnum)


def predict_growth(name, train, test):
    """Predicted log growth from the origin quarter to the target quarter."""
    if name == "Last published value":
        return np.zeros(len(test))
    if name == "Past year's trend":                   # keep growing at last year's average pace
        return test["growth_1y"].to_numpy() / 4 * test["horizon"].to_numpy()
    rule = test["cut_rule_log_change"].to_numpy()
    if name == "Last value + coverage rule":          # no change, except the expected loss from a coverage cut
        return rule
    # The models start from the coverage rule and learn what it misses.
    # Bigger states count more (square root of size), matching how accuracy is scored.
    make, cols = MODELS[name]
    model = make()
    weight = np.sqrt(train["rx_origin"])
    if hasattr(model, "steps"):                       # a pipeline passes the weights to its last step
        fit_args = {f"{model.steps[-1][0]}__sample_weight": weight}
    else:
        fit_args = {"sample_weight": weight}
    model.fit(train[cols], train["target_log_growth"] - train["cut_rule_log_change"], **fit_args)
    pred = rule + model.predict(test[cols])
    # Right after a coverage cut the model has almost no comparable history (its one example,
    # North Carolina, reinstated coverage and bounced back), so it wrongly expects a rebound.
    # For those states, use the coverage rule alone: no rebound unless coverage returns.
    after_cut = ((test["coverage_cut_recent"] == 1) & (test["coverage_gain_recent"] == 0)
                 & (test["coverage_gain_ahead"] == 0))
    return np.where(after_cut, rule, pred)


# ---------- Testing ----------
known = data[~data["live"].astype(bool)]
origins = sorted(known.loc[known["k_target"] >= qnum(FIRST_TEST_TARGET), "k_origin"].unique())
results = []
for k in origins:
    train = known[known["k_target"] <= k]             # outcomes already published at origin k
    test = known[(known["k_origin"] == k) & (known["k_target"] >= qnum(FIRST_TEST_TARGET))]
    for name in MODELS:
        out = test[["state", "origin", "target_quarter", "horizon", "rx_origin", "rx_target",
                    "coverage_cut_ahead", "coverage_restricted_ahead", "coverage_gain_ahead"]].copy()
        out["model"] = name
        out["pred_growth"] = predict_growth(name, train, test)
        results.append(out)
tests = pd.concat(results, ignore_index=True)
tests["pred_rx"] = tests["rx_origin"] * np.exp(tests["pred_growth"])
tests["log_error"] = np.log(tests["rx_target"] / tests["pred_rx"])     # + means the forecast was too low
tests["abs_error"] = (tests["rx_target"] - tests["pred_rx"]).abs()
tests["pct_error"] = tests["abs_error"] / tests["rx_target"] * 100


def score(df):
    return pd.Series({
        "WAPE_%": df["abs_error"].sum() / df["rx_target"].sum() * 100,   # weighted by state size
        "median_%_error": df["pct_error"].median(),                      # a typical state
        "n": len(df),
    })


changed = tests[(tests["coverage_cut_ahead"] == 1) | (tests["coverage_gain_ahead"] == 1)
               | (tests["coverage_restricted_ahead"] == 1)]
scores = pd.concat({
    "all": tests.groupby("model").apply(score),
    "1 quarter ahead": tests[tests["horizon"] == 1].groupby("model").apply(score),
    "2 quarters ahead": tests[tests["horizon"] == 2].groupby("model").apply(score),
    "coverage changed": changed.groupby("model").apply(score),
}, names=["rows", "model"]).reset_index()
scores["n"] = scores["n"].astype(int)

print(f"Test: {tests['target_quarter'].min()} to {tests['target_quarter'].max()}, "
      f"{tests.loc[tests['model'] == 'Ridge regression'].shape[0]} state forecasts per model\n")
for rows, table in scores.groupby("rows", sort=False):
    print(f"{rows} (n={table['n'].iloc[0]})")
    print(table.set_index("model")[["WAPE_%", "median_%_error"]].sort_values("WAPE_%").round(1).to_string(), "\n")

# How often the actual value fell inside the forecast range, using only errors seen before each test quarter
inside = []
for name, g in tests.groupby("model"):
    for k_t in sorted(g["target_quarter"].map(qnum).unique()):
        past = g[g["target_quarter"].map(qnum) < k_t - 1]           # errors already known at the time
        now = g[g["target_quarter"].map(qnum) == k_t]
        for h, cur in now.groupby("horizon"):
            prev = past.loc[past["horizon"] == h, "log_error"]
            if len(prev) >= 50:
                lo, hi = prev.quantile(RANGE)
                inside.append({"model": name, "inside": cur["log_error"].between(lo, hi).mean(), "n": len(cur)})
inside = pd.DataFrame(inside)
cover = inside.groupby("model").apply(lambda d: np.average(d["inside"], weights=d["n"]) * 100)
print(f"Share of actual values inside the {int((RANGE[1] - RANGE[0]) * 100)}% forecast range:")
print(cover.round(0).to_string(), "\n")


# ---------- Live forecasts: train on everything published, predict the unpublished quarters ----------
best = scores[scores["rows"] == "all"].set_index("model")["WAPE_%"].idxmin()
live = data[data["live"].astype(bool) & (data["k_origin"] == data["k_origin"].max())]
growth = predict_growth(best, known, live)
errors = tests[tests["model"] == best]
forecast = live[["state", "origin", "target_quarter", "horizon", "rx_origin", "coverage_cut_ahead"]].copy()
forecast["model"], forecast["pred_growth"] = best, growth
forecast["pred_rx"] = forecast["rx_origin"] * np.exp(growth)
for h, idx in forecast.groupby("horizon").groups.items():
    lo, hi = errors.loc[errors["horizon"] == h, "log_error"].quantile(RANGE)
    forecast.loc[idx, "pred_rx_low"] = forecast.loc[idx, "pred_rx"] * np.exp(lo)
    forecast.loc[idx, "pred_rx_high"] = forecast.loc[idx, "pred_rx"] * np.exp(hi)
forecast["live"] = True
print(f"Live forecasts with {best}, from {forecast['origin'].iloc[0]} (latest published):")
summary = forecast.groupby("target_quarter")[["rx_origin", "pred_rx", "pred_rx_low", "pred_rx_high"]].sum()
print((summary / 1e6).round(2).rename(columns=lambda c: c + " (M)").to_string())

tests["live"] = False
all_forecasts = pd.concat([tests, forecast], ignore_index=True)
all_forecasts.to_csv("data/clean/forecasts.csv", index=False)
scores.to_csv("data/clean/model_scores.csv", index=False)
all_forecasts.to_sql("forecasts", con, if_exists="replace", index=False)
scores.to_sql("model_scores", con, if_exists="replace", index=False)
con.close()
