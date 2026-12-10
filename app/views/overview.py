"""All states: forecast warnings first, then a sortable table and a ranking."""
import altair as alt
import pandas as pd
import streamlit as st
from common import BLUE, FLAG_COLUMNS, flag_table, load

d = load()
rates, fc, flags = d["rates"], d["forecasts"], d["flags"]
latest = rates[rates["label"] == d["latest"]].set_index("state")
live = fc[fc["live"]].sort_values("target_quarter").groupby("state").last()   # furthest-ahead forecast
target = live["target_quarter"].iloc[0] if len(live) else "n/a"

st.title("GLP-1 prescriptions in every state's Medicaid program")
st.caption(f"Published data through {d['latest']}; forecasts through {target}.")

st.subheader("Early warnings")
warn = flags[flags["live"]]
if len(warn):
    st.dataframe(flag_table(warn, d["name_of"], with_state=True), hide_index=True, width="stretch",
                 column_config=FLAG_COLUMNS)
else:
    st.write("No unusual changes expected.")

st.subheader("All states")
table = pd.DataFrame({
    "State": latest.index.map(d["name_of"]),
    f"Prescriptions, {d['latest']}": latest["prescriptions"],
    "Per 1,000 enrollees": latest["rx_per_1000"].round(1),
    f"Forecast, {target}": live["pred_rx"].reindex(latest.index).round(0),
    "Forecast change": ((live["pred_rx"] / live["rx_origin"] - 1) * 100).reindex(latest.index).round(0),
    "Hidden for privacy": (latest["n_suppressed"] / latest["n_rows"] * 100).round(0),
    "Flags (all time)": flags.groupby("state").size().reindex(latest.index).fillna(0).astype(int),
}).sort_values("Forecast change")
st.dataframe(table, hide_index=True, width="stretch", column_config={
    f"Prescriptions, {d['latest']}": st.column_config.NumberColumn(format="localized"),
    f"Forecast, {target}": st.column_config.NumberColumn(format="localized"),
    "Forecast change": st.column_config.NumberColumn(format="%+.0f%%"),
    "Hidden for privacy": st.column_config.NumberColumn(format="%.0f%%"),
})
st.caption("Blank forecasts: too few prescriptions to forecast reliably. 'Hidden for privacy' is the share of "
           "records with under 11 prescriptions, which Medicaid hides; high values mean undercounted totals.")

st.subheader(f"Prescriptions per 1,000 Medicaid enrollees, {d['latest']}")
rank = table.dropna(subset=["Per 1,000 enrollees"])
chart = alt.Chart(rank).mark_bar(color=BLUE, cornerRadiusEnd=4, size=12).encode(
    alt.X("Per 1,000 enrollees:Q", title=None),
    alt.Y("State:N", sort="-x", title=None, axis=alt.Axis(labelOverlap=False, labelLimit=200)),
    tooltip=["State", alt.Tooltip("Per 1,000 enrollees:Q", format=".1f")],
).properties(height=len(rank) * 20)
st.altair_chart(chart, use_container_width=True)
st.caption("Differences reflect each state's coverage rules, who is enrolled, and how many counts are hidden.")
