"""Charts, growth correlations and baseline forecasts for the report. Reads data/clean/glp1.db.

Saves three PNGs to figures/ and prints the numbers.
"""
import sqlite3
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FIG = Path("figures"); FIG.mkdir(exist_ok=True)
N_TRAIN = 16        # 2020-2023; the 8 quarters of 2024-2025 are the test period
LAST_YEAR = 2025    # the report covers 2020-2025, even though the database now has 2026 quarters

INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac")
plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 10, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "axes.grid": True, "axes.grid.axis": "y", "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "xtick.color": MUTED, "ytick.color": MUTED,
    "ytick.major.size": 0, "lines.linewidth": 2, "lines.solid_capstyle": "round",
    "savefig.dpi": 200, "savefig.facecolor": "white",
})

con = sqlite3.connect("data/clean/glp1.db")
overall = pd.read_sql(f"SELECT * FROM national_overall WHERE year <= {LAST_YEAR} ORDER BY year, quarter", con)
groups = pd.read_sql("""SELECT year, drug_group, SUM(prescriptions) AS prescriptions
                        FROM medicaid_national JOIN drugs USING (drug)
                        WHERE year <= {LAST_YEAR}
                        GROUP BY year, drug_group""".format(LAST_YEAR=LAST_YEAR), con)
con.close()
trends = pd.read_csv("data/clean/trends_us.csv", parse_dates=["date"], index_col="date")
trends = trends[trends.index.year <= LAST_YEAR]


# ---------- Charts ----------
def finish(fig, name, source):
    fig.text(0.01, 0.01, source, fontsize=8, color=MUTED, ha="left", va="bottom")
    fig.savefig(FIG / name)
    plt.close(fig)
    print("saved", FIG / name)


def title(fig, main, sub):
    fig.text(0.01, 0.975, main, fontsize=13, fontweight="bold", ha="left", va="top")
    fig.text(0.01, 0.92, sub, fontsize=10, color=MUTED, ha="left", va="top")


# 1. Two panels rather than two y-axes, because the units are unrelated
x = overall["year"] + (overall["quarter"] - 1) / 4
fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
fig.subplots_adjust(left=0.08, right=0.93, top=0.81, bottom=0.11, hspace=0.35)
title(fig, "Searches leveled off in 2024, but prescriptions kept climbing", "US, by quarter, 2020-2025")
for ax, y, color, label, last in [
    (axes[0], overall["prescriptions"] / 1e6, BLUE, "Medicaid GLP-1 prescriptions (millions)", "{:.1f}M"),
    (axes[1], overall["interest"], ORANGE, "Google search interest (five terms added together)", "{:.0f}"),
]:
    ax.plot(x, y, color=color)
    ax.plot(x.iloc[-1], y.iloc[-1], "o", color=color, ms=7, mec="white", mew=1.5)
    ax.annotate(last.format(y.iloc[-1]), (x.iloc[-1], y.iloc[-1]), xytext=(8, 0),
                textcoords="offset points", va="center")
    ax.set_title(label, loc="left", fontsize=10)
    ax.set_ylim(0)
    ax.set_xticks(range(2020, 2026))
finish(fig, "01_prescriptions_vs_searches.png",
       "Sources: Medicaid State Drug Utilization Data; Google Trends (100 = peak month of any one term).")

# 2. Share of prescriptions by active ingredient
share = groups.pivot(index="year", columns="drug_group", values="prescriptions").fillna(0)
share = share.div(share.sum(axis=1), axis=0) * 100
fig, ax = plt.subplots(figsize=(8, 5))
fig.subplots_adjust(left=0.08, right=0.71, top=0.83, bottom=0.12)
title(fig, "Semaglutide and tirzepatide have displaced older GLP-1 drugs",
      "Share of Medicaid GLP-1 prescriptions by active ingredient (%)")
bottom = np.zeros(len(share))
for group, color, brands in [
    ("semaglutide", BLUE, "Ozempic, Wegovy, Rybelsus"), ("tirzepatide", ORANGE, "Mounjaro, Zepbound"),
    ("dulaglutide", AQUA, "Trulicity"), ("liraglutide", YELLOW, "Victoza, Saxenda, generic"),
    ("exenatide", MAGENTA, "Byetta, Bydureon"),
]:
    v = share[group].to_numpy()
    ax.bar(share.index, v, bottom=bottom, width=0.6, color=color, edgecolor="white", linewidth=1.5,
           label=f"{group.capitalize()}\n({brands})")
    for year, value, base in zip(share.index, v, bottom):
        if value >= 6:
            ax.text(year, base + value / 2, f"{value:.0f}%", ha="center", va="center", fontsize=9,
                    color="white" if color == BLUE else "#0b0b0b")
    bottom += v
ax.set_ylim(0, 100)
handles, labels = ax.get_legend_handles_labels()
ax.legend(handles[::-1], labels[::-1], loc="center left", bbox_to_anchor=(1.01, 0.5),
          frameon=False, fontsize=8, labelspacing=1.1)
finish(fig, "02_share_by_ingredient.png",
       "Source: Medicaid State Drug Utilization Data, national totals. Shares under 6% are not labeled.")

# 3. Search interest by term
fig, ax = plt.subplots(figsize=(8, 5))
fig.subplots_adjust(left=0.07, right=0.84, top=0.77, bottom=0.12)
title(fig, "Ozempic searches peaked in May 2024 while Zepbound kept rising",
      "US Google search interest by month (100 = highest month of any term)")
label_y = {"Ozempic": 52, "Zepbound": 45, "Wegovy": 32, "Mounjaro": 26, "semaglutide": 20}
for term, color in [("Ozempic", BLUE), ("Zepbound", ORANGE), ("Wegovy", AQUA),
                    ("Mounjaro", "#444444"), ("semaglutide", "#a3a3a3")]:
    s = trends[term]
    s = s[s.index >= s[s > 0].index[0]]         # start each line when searches first register
    ax.plot(s.index, s, color=color, label=term)
    ax.annotate(f"{term} {s.iloc[-1]}", (s.index[-1], s.iloc[-1]),
                xytext=(s.index[-1] + pd.Timedelta(days=60), label_y[term]), va="center", fontsize=9,
                annotation_clip=False, arrowprops={"arrowstyle": "-", "color": AXIS, "lw": 0.8})
ax.set_ylim(0, 105)
ax.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncol=5, frameon=False, fontsize=9)
finish(fig, "03_search_interest_by_drug.png", "Source: Google Trends. Values are relative, not counts of searches.")


# ---------- Do searches lead prescriptions? ----------
# Quarterly growth (log change), because two series that both rise always correlate in levels
rx = overall["prescriptions"].astype(float)
g_rx = np.log(rx).diff()
g_search = np.log(overall["interest"]).diff()

print(f"\nCorrelation of levels: {rx.corr(overall['interest']):.2f} (inflated by the shared upward trend)")
print("Correlation of growth, searches leading by 0-4 quarters:")
rows = []
for lag in range(5):
    pairs = pd.DataFrame({"rx": g_rx, "search": g_search.shift(lag)})
    train = pairs.iloc[:N_TRAIN].dropna()
    full = pairs.dropna()
    rows.append({"lag": lag, "r_2020_2023": train["rx"].corr(train["search"]), "n_train": len(train),
                 "r_all": full["rx"].corr(full["search"]), "n_all": len(full)})
print(pd.DataFrame(rows).round(2).to_string(index=False))


# ---------- Forecasts: predict each test quarter using only earlier quarters ----------
def fit_predict(X, y, x_next):
    """Least squares with an intercept, then one prediction."""
    coef = np.linalg.lstsq(np.column_stack([np.ones(len(y)), X]), y, rcond=None)[0]
    return coef[0] + np.dot(coef[1:], x_next)


forecasts = []
for t in range(N_TRAIN, len(rx)):
    past, gr, gs = rx[:t].to_numpy(), g_rx[1:t].to_numpy(), g_search[1:t].to_numpy()
    last = past[-1]
    forecasts.append({
        "Straight-line trend": fit_predict(np.arange(t)[:, None], past, [t]),
        "Last quarter's value": last,
        "Average past growth": last * np.exp(gr.mean()),
        "Last growth": last * np.exp(fit_predict(gr[:-1, None], gr[1:], [gr[-1]])),
        "Last growth + last search growth": last * np.exp(
            fit_predict(np.column_stack([gr[:-1], gs[:-1]]), gr[1:], [gr[-1], gs[-1]])),
    })
forecasts = pd.DataFrame(forecasts, index=overall.index[N_TRAIN:])
actual = rx[N_TRAIN:]
error = forecasts.sub(actual, axis=0).abs()
scores = pd.DataFrame({"MAPE_%": error.div(actual, axis=0).mean() * 100, "MAE": error.mean()})
print(f"\nForecast error over {len(actual)} test quarters (2024-2025):")
print(scores.sort_values("MAPE_%", ascending=False).round({"MAPE_%": 1, "MAE": 0}).to_string())

pct = error.div(actual, axis=0) * 100
pct.insert(0, "quarter", overall["year"].astype(str) + " Q" + overall["quarter"].astype(str))
print("\nPercent error by quarter:")
print(pct[["quarter", "Average past growth", "Last growth + last search growth"]].round(1).to_string(index=False))
