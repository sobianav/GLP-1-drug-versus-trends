"""One state: history, forecast, flags, drug mix and coverage changes."""
import altair as alt
import pandas as pd
import streamlit as st
from common import (BLUE, FLAG_COLUMNS, GROUP_COLORS, MUTED, ORANGE, flag_table, fmt_count, fmt_pct,
                    label_to_date, load)

d = load()
names = d["names"].sort_values("name")
names = names[names["state"].isin(d["rates"]["state"])]          # states with enrollment data (no PR)
choice = st.selectbox("State", names["name"], index=int((names["name"] == "Massachusetts").argmax()))
code = names.loc[names["name"] == choice, "state"].iloc[0]

hist = d["rates"][d["rates"]["state"] == code].sort_values("date")
fc = d["forecasts"][(d["forecasts"]["state"] == code) & d["forecasts"]["live"]].sort_values("target_quarter")
flags = d["flags"][d["flags"]["state"] == code]
events = d["events"][d["events"]["state"] == code].sort_values("effective_date")
last = hist.iloc[-1]
year_ago = hist[hist["date"] == last["date"] - pd.DateOffset(years=1)]

st.title(f"GLP-1 prescriptions in {choice} Medicaid")
st.caption(f"Medicaid has published data through {d['latest']}. Later quarters are forecasts.")

# ---------- Headline numbers ----------
c1, c2, c3, c4 = st.columns(4)
yoy = (last["prescriptions"] / year_ago["prescriptions"].iloc[0] - 1) * 100 if len(year_ago) else None
c1.metric(f"Prescriptions, {last['label']}", fmt_count(last["prescriptions"]),
          delta=f"{yoy:+.0f}% vs a year earlier" if yoy is not None else None)
c2.metric(f"Per 1,000 enrollees, {last['label']}", f"{last['rx_per_1000']:.0f}")
if len(fc):
    f4 = fc.iloc[-1]
    c3.metric(f"Forecast, {f4['target_quarter']}", fmt_count(f4["pred_rx"]),
              delta=f"{(f4['pred_rx'] / last['prescriptions'] - 1) * 100:+.0f}% vs {last['label']}",
              delta_color="off")
    c3.caption(f"Likely range {fmt_count(f4['pred_rx_low'])} to {fmt_count(f4['pred_rx_high'])}")
else:
    c3.metric("Forecast", "n/a")
    c3.caption("Too few prescriptions to forecast reliably")
spend = d["spending"][(d["spending"]["state"] == code) & (d["spending"]["year"] == 2025)]["spending"]
c4.metric("Medicaid spending, 2025", "$" + fmt_count(spend.iloc[0]) if len(spend) else "n/a")
c4.caption("Before manufacturer rebates")

# ---------- History and forecast ----------
published = hist.assign(series="Published", value=hist["prescriptions"])[["date", "label", "series", "value"]]
start = pd.DataFrame({"date": [last["date"]], "label": [last["label"]], "value": [last["prescriptions"]],
                      "low": [last["prescriptions"]], "high": [last["prescriptions"]]})
ahead = pd.DataFrame({"date": fc["target_quarter"].map(label_to_date), "label": fc["target_quarter"],
                      "value": fc["pred_rx"], "low": fc["pred_rx_low"], "high": fc["pred_rx_high"]})
forecast = pd.concat([start, ahead], ignore_index=True).assign(series="Forecast")

color = alt.Color("series:N", title=None, scale=alt.Scale(domain=["Published", "Forecast"], range=[BLUE, ORANGE]),
                  legend=alt.Legend(orient="top-left"))
x = alt.X("date:T", title=None, axis=alt.Axis(format="%Y", tickCount="year", grid=False))
y = alt.Y("value:Q", title="Prescriptions per quarter", axis=alt.Axis(format="~s"), scale=alt.Scale(zero=True))
tip = [alt.Tooltip("label:N", title="Quarter"), alt.Tooltip("value:Q", title="Prescriptions", format=",.0f")]

layers = [
    alt.Chart(published).mark_line(strokeWidth=2).encode(x, y, color),
    alt.Chart(published).mark_point(size=60, filled=True, opacity=0).encode(x, y, color, tooltip=tip),
]
if len(fc):
    layers += [
        alt.Chart(forecast).mark_area(opacity=0.15, color=ORANGE).encode(x, alt.Y("low:Q"), alt.Y2("high:Q")),
        alt.Chart(forecast).mark_line(strokeWidth=2, strokeDash=[6, 4]).encode(x, y, color),
        alt.Chart(forecast.iloc[1:]).mark_point(size=60, filled=True).encode(
            x, y, color, tooltip=tip + [alt.Tooltip("low:Q", title="Range from", format=",.0f"),
                                        alt.Tooltip("high:Q", title="Range to", format=",.0f")]),
    ]
if len(events):
    ev = events.assign(date=pd.to_datetime(events["effective_date"]),
                       text=events["change"].str.capitalize(),
                       row=[12 + 16 * (i % 2) for i in range(len(events))])   # alternate heights so labels don't collide
    layers += [
        alt.Chart(ev).mark_rule(color=MUTED, strokeWidth=1).encode(
            x, tooltip=[alt.Tooltip("effective_date:N", title="Date"), alt.Tooltip("details:N", title="Change")]),
        alt.Chart(ev).mark_text(align="left", dx=4, dy=-4, baseline="bottom", color=MUTED, fontSize=11,
                                angle=0).encode(x, y=alt.Y("row:Q", scale=None), text="text:N"),
    ]
st.subheader("Prescriptions by quarter")
st.altair_chart(alt.layer(*layers).properties(height=380), use_container_width=True)
st.caption(f"{last['label']} is the newest published quarter and may still be revised. The shaded band is "
           "the range that held 80% of the model's past errors. Grey lines mark coverage changes for weight-loss use.")
if last["n_suppressed"] / last["n_rows"] >= 0.4:
    st.warning(f"{last['n_suppressed'] / last['n_rows']:.0%} of {choice}'s records are hidden for privacy "
               "(under 11 prescriptions each), so its totals are undercounted and less reliable.")

# ---------- Flags ----------
st.subheader("Unusual changes")
if len(flags):
    st.dataframe(flag_table(flags, d["name_of"]), hide_index=True, width="stretch",
                 column_config=FLAG_COLUMNS)
else:
    st.write("No unusual changes flagged for this state.")

# ---------- Drug mix ----------
st.subheader("Which drugs")
mix = d["mix"][(d["mix"]["state"] == code) & d["mix"]["prescriptions"].notna()].copy()   # one blank would hide a year
mix["period"] = mix["year"].astype(str).where(mix["year"] < 2026, "2026 (Jan-Jun)")
groups = [g for g in GROUP_COLORS if g in set(mix["drug_group"])]
mix_chart = alt.Chart(mix).mark_bar(stroke="white", strokeWidth=1).encode(
    alt.X("period:O", title=None, axis=alt.Axis(labelAngle=0)),
    alt.Y("sum(prescriptions):Q", stack="normalize", title="Share of prescriptions", axis=alt.Axis(format="%")),
    alt.Color("drug_group:N", title="Active ingredient",
              scale=alt.Scale(domain=groups, range=[GROUP_COLORS[g] for g in groups])),
    order=alt.Order("drug_group:N"),
    tooltip=[alt.Tooltip("period:O", title="Year"), alt.Tooltip("drug_group:N", title="Ingredient"),
             alt.Tooltip("sum(prescriptions):Q", title="Prescriptions", format=",.0f")],
).properties(height=300)
st.altair_chart(mix_chart, use_container_width=True)
st.caption("Semaglutide: Ozempic, Wegovy, Rybelsus. Tirzepatide: Mounjaro, Zepbound. Dulaglutide: Trulicity. "
           "Liraglutide: Victoza, Saxenda, generic. Exenatide: Byetta, Bydureon, generic. Orforglipron: Foundayo.")

# ---------- Coverage changes ----------
st.subheader("Coverage changes for weight-loss use")
if len(events):
    st.dataframe(pd.DataFrame({"Date": events["effective_date"], "Change": events["change"],
                               "Drugs": events["drugs"], "Details": events["details"],
                               "Source": events["source_url"]}),
                 hide_index=True, width="stretch",
                 column_config={"Source": st.column_config.LinkColumn(display_text="source"),
                                "Details": st.column_config.TextColumn(width="large")})
else:
    st.write("No coverage changes recorded for this state. The list is hand-collected and may be incomplete.")
