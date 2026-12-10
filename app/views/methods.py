"""Sources, how the forecast works, and what the tool can't tell you."""
import streamlit as st
from common import load

d = load()

st.title("Methods and limits")
st.markdown(f"""
### What this tool does
Medicaid publishes each state's prescription data months after a quarter ends (currently through
**{d['latest']}**). This tool estimates GLP-1 prescriptions for the quarters not yet published, in the 50 states
and DC, and flags unusual changes.

### Data
| Source | What it gives | Notes |
|---|---|---|
| Medicaid State Drug Utilization Data (CMS) | Prescriptions and spending by state, drug and quarter, 2020 onward | Counts under 11 are hidden for privacy; spending is before manufacturer rebates |
| Medicaid enrollment (CMS) | Monthly enrollment by state | Used for prescriptions per 1,000 enrollees |
| Google Trends | US search interest in Ozempic, Wegovy, Mounjaro, Zepbound, semaglutide | National only; relative values, not counts |
| Coverage changes | Hand-collected list, each with a source | May be incomplete |

### How the forecast works
1. **Coverage rule.** When a state ends coverage for weight loss, expect the weight-loss brands' share
   (Wegovy, Zepbound, Saxenda) to disappear. For two quarters after a cut, assume no rebound unless coverage returns.
2. **Model.** {d['best']} learns what the rule misses, from each state's recent growth, drug mix,
   enrollment, national trends and Google searches.
3. **Range.** The shaded range holds 80% of the model's past errors.

### Unusual-change flags
- **Expected change:** the forecast predicts a change of 25% or more that is also at least twice the state's
  usual quarterly swing.
- **Surprise:** a published quarter fell outside the range holding 95% of past errors, and at least 20% from the
  forecast.
- States with fewer than 2,000 prescriptions a quarter are not flagged.

### What it can't tell you
- **Medicaid only.** Not private insurance, Medicare, or people paying cash.
- **Prescriptions, not patients or outcomes.** Nothing about who takes the drugs or how they work.
- **No price for patients.** Spending is what Medicaid paid before rebates.
- **Why a drug was prescribed.** Diabetes and weight-loss use can't be separated.
- **A flag isn't a verdict.** Reasons shown are the most likely explanation, not a confirmed cause.
""")
