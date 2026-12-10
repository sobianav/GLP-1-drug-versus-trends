"""GLP-1 Medicaid tracker. Run from the project folder:  streamlit run app/app.py"""
import sys
from pathlib import Path
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))   # lets the pages import common.py however the app starts

st.set_page_config(page_title="GLP-1 Medicaid Tracker", layout="wide")

pages = st.navigation([
    st.Page("views/state.py", title="State", default=True),
    st.Page("views/overview.py", title="All states"),
    st.Page("views/accuracy.py", title="Accuracy"),
    st.Page("views/figures.py", title="National trends"),
    st.Page("views/methods.py", title="Methods & limits"),
])
pages.run()
