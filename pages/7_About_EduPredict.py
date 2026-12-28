"""About EduPredict AI page."""

from __future__ import annotations

import streamlit as st

from src.config import BRAND_NAME, BRAND_TAGLINE, DISCLAIMER_TEXT
from src.ui import render_page_header

render_page_header(
    title=f"About {BRAND_NAME}",
    subtitle=f"{BRAND_TAGLINE} — an honest, artifact-driven educational ML web application.",
    eyebrow="PRODUCT",
)

st.markdown(
    """
    **EduPredict AI** packages experimental machine learning artifacts developed on the
    *Education in Egypt* dataset (50,000 student records) into a clean, inspectable Streamlit
    application suitable for technical review, academic presentation, and portfolio demonstration.
    """
)

c1, c2 = st.columns(2)
with c1:
    st.markdown('<div class="ep-panel">', unsafe_allow_html=True)
    st.markdown('<div class="ep-panel-title">Design Principles</div>', unsafe_allow_html=True)
    st.markdown(
        """
        - **Artifact Fidelity**: Every input feature, label ID, and metric is loaded directly from saved artifacts.
        - **Transparency**: Near-baseline model accuracy is disclosed plainly rather than masked with marketing claims.
        - **Real Explainability**: Local sensitivity scores come strictly from live model forward passes.
        - **Privacy by Default**: Student inputs stay in ephemeral session memory and are never logged or stored.
        """
    )
    st.markdown("</div>", unsafe_allow_html=True)

with c2:
    st.markdown('<div class="ep-panel">', unsafe_allow_html=True)
    st.markdown('<div class="ep-panel-title">Technology Stack</div>', unsafe_allow_html=True)
    st.markdown(
        """
        - **Application Framework**: Python, Streamlit (multipage navigation)
        - **Machine Learning**: PyTorch, Hugging Face Transformers (`BERT`), Keras / TensorFlow (`LSTM`), Scikit-learn
        - **Data & Analytics**: Pandas, NumPy, Joblib
        - **Visualization**: Plotly with custom EduPredict theme
        - **Deployment**: GitHub + Hugging Face Hub (large BERT weights) + Streamlit Community Cloud
        """
    )
    st.markdown("</div>", unsafe_allow_html=True)

st.markdown(
    f'<div class="ep-disclaimer"><strong>Responsible Use Notice:</strong> {DISCLAIMER_TEXT}</div>',
    unsafe_allow_html=True,
)
