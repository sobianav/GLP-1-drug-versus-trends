"""Shared data loading, colors and helpers for the app. Everything comes from data/clean/glp1.db."""
import sqlite3
from pathlib import Path
import pandas as pd
import streamlit as st

DB = Path(__file__).resolve().parent.parent / "data" / "clean" / "glp1.db"

# Chart colors (validated categorical palette, fixed order) and chrome
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"
MUTED, GRID = "#666666", "#e7e7e7"
GROUP_COLORS = {                        # each ingredient keeps its color on every chart
    "semaglutide": BLUE, "tirzepatide": ORANGE, "dulaglutide": AQUA,
    "liraglutide": YELLOW, "exenatide": MAGENTA, "orforglipron": GREEN,
}


def qdate(year, quarter):
    """First day of a quarter, for time axes."""
    return pd.to_datetime(pd.DataFrame({"year": year, "month": (quarter - 1) * 3 + 1, "day": 1}))


def label_to_date(label):
    """'2026 Q3' -> first day of that quarter."""
    return pd.Timestamp(int(label[:4]), (int(label[-1]) - 1) * 3 + 1, 1)


@st.cache_data
def load():
    con = sqlite3.connect(DB)
    q = lambda sql: pd.read_sql(sql, con)
    data = {
        "names": q("SELECT code AS state, name FROM states"),
        "rates": q("SELECT * FROM state_rates"),
        "mix": q("""SELECT u.state, u.year, u.quarter, d.drug_group, SUM(u.prescriptions) AS prescriptions
                    FROM medicaid_utilization u JOIN drugs d USING (drug)
                    GROUP BY u.state, u.year, u.quarter, d.drug_group"""),
        "spending": q("""SELECT state, year, SUM(total_amount) AS spending
                         FROM medicaid_utilization GROUP BY state, year"""),
        "scores": q("SELECT * FROM model_scores"),
        "flags": q("SELECT * FROM flags"),
        "events": q("SELECT * FROM coverage_events"),
    }
    best = data["scores"].query("rows == 'all'").set_index("model")["WAPE_%"].idxmin()
    data["best"] = best
    data["forecasts"] = q(f"SELECT * FROM forecasts WHERE model = '{best}'")
    con.close()

    rates = data["rates"]
    rates["date"] = qdate(rates["year"], rates["quarter"])
    rates["label"] = rates["year"].astype(str) + " Q" + rates["quarter"].astype(str)
    data["mix"]["date"] = qdate(data["mix"]["year"], data["mix"]["quarter"])
    for key in ("forecasts", "flags"):
        data[key]["live"] = data[key]["live"].astype(bool)
    data["latest"] = rates.loc[rates["date"].idxmax(), "label"]
    data["name_of"] = dict(zip(data["names"]["state"], data["names"]["name"]))
    return data


def fmt_count(x):
    """1,284 / 12.9K / 1.2M"""
    if pd.isna(x):
        return "n/a"
    for div, unit in ((1e6, "M"), (1e3, "K")):
        if abs(x) >= div:
            return f"{x / div:.1f}{unit}"
    return f"{x:,.0f}"


def fmt_pct(x):
    return "n/a" if pd.isna(x) else f"{x:+.0f}%"


def flag_table(flags, name_of, with_state=False):
    """Flags shaped for st.dataframe, newest first."""
    pct = lambda s: s.map(lambda x: "" if pd.isna(x) else f"{x:+.0f}%")
    out = pd.DataFrame({
        "Quarter": flags["target_quarter"],
        "Type": flags["flag"].map({"expected": "Expected change", "surprise": "Surprise"})
                + flags["live"].map({True: " (forecast)", False: ""}),
        "Forecast change": pct(flags["expected_change_pct"]),
        "Actual change": pct(flags["change_pct"].where(flags["flag"] == "surprise")),
        "Likely reason": flags["reason"],
        "Source": flags["source_url"].fillna(""),
    })
    if with_state:
        out.insert(0, "State", flags["state"].map(name_of))
    return out.sort_values("Quarter", ascending=False)


FLAG_COLUMNS = {
    "Likely reason": st.column_config.TextColumn(width="large"),
    "Source": st.column_config.LinkColumn(display_text="source"),
}
