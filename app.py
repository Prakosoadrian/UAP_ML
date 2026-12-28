"""EduPredict AI — Streamlit Multipage Application Entrypoint."""

from __future__ import annotations

import streamlit as st

from src.config import BRAND_NAME, BRAND_TAGLINE
from src.ui import apply_design_system, render_sidebar_brand

st.set_page_config(
    page_title=f"{BRAND_NAME} — {BRAND_TAGLINE}",
    page_icon="E",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_design_system()
render_sidebar_brand()

pages = [
    st.Page("pages/1_Overview.py", title="Overview", icon=":material/dashboard:", default=True),
    st.Page("pages/2_Student_Prediction.py", title="Student Prediction", icon=":material/analytics:"),
    st.Page("pages/3_Model_Comparison.py", title="Model Comparison", icon=":material/compare_arrows:"),
    st.Page("pages/4_Explainable_AI.py", title="Explainable AI", icon=":material/psychology:"),
    st.Page("pages/5_Dataset_Explorer.py", title="Dataset Explorer", icon=":material/table_view:"),
    st.Page("pages/6_Model_Information.py", title="Model Information", icon=":material/info:"),
    st.Page("pages/7_About_EduPredict.py", title="About EduPredict", icon=":material/menu_book:"),
    st.Page("pages/8_Data_Signal_Audit.py", title="Data Signal Audit", icon=":material/fact_check:"),
]

navigation = st.navigation(pages)
navigation.run()
