"""The national charts from the report (2020-2025), each with a short description."""
from pathlib import Path
import streamlit as st

FIG = Path(__file__).resolve().parents[2] / "figures"      # made by src/05_analysis.py

st.title("National trends, 2020-2025")
st.write("These charts come from the project's first analysis, which asked whether GLP-1 drugs became more or "
         "less popular over time. They use national totals for 2020-2025.")

FIGURES = [
    ("01_prescriptions_vs_searches.png", "Searches leveled off, prescriptions kept climbing", """
Medicaid GLP-1 prescriptions rose almost every quarter, from about 430,000 in early 2020 to 3.0 million at the end
of 2025, roughly seven times higher. Google searches took off in late 2022 and 2023, peaked in spring 2024 and then
leveled off, while prescriptions kept growing. Searches show public interest and news attention, not use, so the two
can drift apart. The charts are drawn separately because their units can't be compared.
"""),
    ("02_share_by_ingredient.png", "Semaglutide and tirzepatide replaced older drugs", """
In 2020, older drugs such as dulaglutide (Trulicity) and liraglutide (Victoza) made up most Medicaid GLP-1
prescriptions, and semaglutide was 17%. By 2025, semaglutide (Ozempic, Wegovy, Rybelsus) was 52% and tirzepatide
(Mounjaro, Zepbound), which first appeared in 2022, was 28%. Dulaglutide peaked at 52% in 2022 and fell to 17%.
"""),
    ("03_search_interest_by_drug.png", "Ozempic searches peaked while Zepbound kept rising", """
Ozempic dominated searches and peaked in May 2024, the highest month for any term (scored 100). By December 2025 it
had fallen to about half that level, while Zepbound, approved for weight loss in late 2023, kept rising and nearly
caught up. Values are relative: 100 is the single busiest month for any of the five terms, not a count of searches.
"""),
]

for n, (file, heading, text) in enumerate(FIGURES, start=1):
    st.subheader(f"Figure {n}")                      # the chart image carries its own title
    st.image(str(FIG / file), use_container_width=True)
    st.markdown(text.strip())
    st.divider()

st.caption("Sources: Medicaid State Drug Utilization Data (national totals) and Google Trends. "
           "Charts made by src/05_analysis.py.")
