"""How accurate the forecasts were, compared with simple baselines."""
import altair as alt
import pandas as pd
import streamlit as st
from common import BLUE, MUTED, load

d = load()
scores, fc = d["scores"], d["forecasts"]
tests = fc[~fc["live"]]

st.title("How accurate is the forecast?")
st.write(f"Tested on {tests['target_quarter'].min()} to {tests['target_quarter'].max()}: for each quarter, the "
         "model was trained only on data published before it, then predicted every state one and two quarters "
         f"ahead ({len(tests):,} forecasts). The tool uses **{d['best']}**.")

view = st.radio("Forecasts", ["all", "1 quarter ahead", "2 quarters ahead", "coverage changed"], horizontal=True)
s = scores[scores["rows"] == view].sort_values("WAPE_%")
s["is_best"] = s["model"] == d["best"]
chart = alt.Chart(s).mark_bar(cornerRadiusEnd=4, size=18).encode(
    alt.X("WAPE_%:Q", title="Error, % of actual prescriptions (lower is better)"),
    alt.Y("model:N", sort="x", title=None, axis=alt.Axis(labelLimit=260)),
    color=alt.condition("datum.is_best", alt.value(BLUE), alt.value("#b6d5f8")),
    tooltip=["model", alt.Tooltip("WAPE_%:Q", format=".1f"), alt.Tooltip("median_%_error:Q", format=".1f")],
)
labels = chart.mark_text(align="left", dx=4).encode(text=alt.Text("WAPE_%:Q", format=".1f"),
                                                    color=alt.value(MUTED))   # text stays in text color
st.altair_chart((chart + labels).properties(height=len(s) * 34), use_container_width=True)
st.caption("Error = total size of misses divided by total prescriptions, so large states count more. "
           "'Last published value' and 'Past year's trend' are the simple baselines to beat.")

st.dataframe(s[["model", "WAPE_%", "median_%_error", "n"]].rename(columns={
    "model": "Method", "WAPE_%": "Error, size-weighted (%)", "median_%_error": "Typical state's error (%)",
    "n": "Forecasts"}).round(1), hide_index=True, width="stretch")

st.subheader("Error by state")
by_state = (tests.groupby("state").agg(error=("pct_error", "median"), n=("pct_error", "size"))
            .reset_index().assign(State=lambda t: t["state"].map(d["name_of"])).sort_values("error"))
st.dataframe(by_state[["State", "error", "n"]].rename(columns={"error": "Typical error (%)", "n": "Forecasts"})
             .round(1), hide_index=True, width="stretch")

st.subheader("Read these results with care")
st.markdown(
    "- The coverage rule and the no-rebound rule after cuts were designed after seeing how the 2026 "
    "cuts played out, which fall in the test period, so these scores are somewhat optimistic.\n"
    "- A fair test is still to come: Massachusetts ended coverage in July 2026, and the forecast for its "
    "Q3 and Q4 2026 was made before that data was published.\n"
    "- Tests use today's revised figures; at the time, early figures were less complete."
)
