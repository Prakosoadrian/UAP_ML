"""Overview dashboard page for EduPredict AI."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import (
    BRAND_TAGLINE,
    CLASS_NAMES,
    FEATURE_COLUMNS,
    LABEL_DISPLAY,
)
from src.evaluation import (
    BASELINE_THREE_CLASS,
    generate_honest_comparison_insights,
    load_metrics_json,
    load_model_comparison_df,
)
from src.model_loader import get_model_status_summary
from src.ui import render_kpi_card, render_page_header
from src.visualization import plot_model_comparison_grouped

render_page_header(
    title=BRAND_TAGLINE,
    subtitle=(
        "Explore verified evaluation metrics, inspect artifact readiness, and run "
        "student performance tier predictions built on the Education in Egypt dataset."
    ),
    eyebrow="OVERVIEW",
)

status = get_model_status_summary()
ready_models = [name for name, info in status.items() if info["available"]]
active_model_label = ready_models[0] if ready_models else "None"
comparison_df = load_model_comparison_df()
metrics_json = load_metrics_json()

# KPI Row (strictly factual, no invented metrics)
col1, col2, col3, col4 = st.columns(4)
with col1:
    render_kpi_card("Source Dataset", "50,000", "Education in Egypt student records")
with col2:
    render_kpi_card(
        "Artifacts Loaded",
        f"{len(ready_models)} / {len(status)}",
        f"Ready: {', '.join(ready_models) if ready_models else 'None'}",
    )
with col3:
    render_kpi_card(
        "Target Classes",
        str(len(CLASS_NAMES)),
        "Rendah · Sedang · Tinggi (tertiles)",
    )
with col4:
    render_kpi_card(
        "Primary Model",
        active_model_label,
        f"Macro F1 leader: {metrics_json.get('best_model_by_macro_f1', 'N/A')}",
    )

st.markdown("")

left, right = st.columns([1.35, 1])

with left:
    if not comparison_df.empty:
        st.plotly_chart(plot_model_comparison_grouped(comparison_df), use_container_width=True)
    else:
        st.info("Evaluation file `model_comparison.csv` was not found in the artifacts directory.")

with right:
    st.markdown('<div class="ep-panel">', unsafe_allow_html=True)
    st.markdown('<div class="ep-panel-title">Key Experimental Findings</div>', unsafe_allow_html=True)
    insights = generate_honest_comparison_insights(comparison_df)
    for item in insights:
        st.markdown(f"- {item}")
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="ep-panel">', unsafe_allow_html=True)
    st.markdown('<div class="ep-panel-title">Actual Input Schema (5 Features)</div>', unsafe_allow_html=True)
    st.caption(
        "Verified directly from `metadata.json` and `lstm_preprocessor.joblib`. "
        "All 10 subject scores (`Subject_1`–`Subject_10`) were used solely to define the tertile target."
    )
    schema_df = pd.DataFrame(
        {
            "Feature": FEATURE_COLUMNS,
            "Type": ["Numeric" if f == "Student Age" else "Categorical" for f in FEATURE_COLUMNS],
        }
    )
    st.dataframe(schema_df, use_container_width=True, hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)

# Model Readiness & Target Summary
st.markdown("#### Class Definition & Baseline Context")
c1, c2, c3 = st.columns(3)
for col, cls_name, desc in zip(
    (c1, c2, c3),
    CLASS_NAMES,
    (
        "Bottom tertile of mean scores across Subject_1 to Subject_10.",
        "Middle tertile of mean scores across Subject_1 to Subject_10.",
        "Top tertile of mean scores across Subject_1 to Subject_10.",
    ),
):
    with col:
        st.markdown(
            f"""
            <div class="ep-kpi-card">
                <span class="ep-pill ep-pill-{cls_name}">{LABEL_DISPLAY.get(cls_name, cls_name)}</span>
                <div class="ep-kpi-meta" style="margin-top:10px;">{desc}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.markdown(
    f"""
    <div class="ep-disclaimer">
        <strong>Scientific Scope Notice:</strong> Both saved models perform near the
        {BASELINE_THREE_CLASS * 100:.2f}% balanced 3-class random baseline because predictions rely
        only on demographic and educational background attributes. Upload the original dataset in
        <strong>Dataset Explorer</strong> to inspect live score and target distributions.
    </div>
    """,
    unsafe_allow_html=True,
)
