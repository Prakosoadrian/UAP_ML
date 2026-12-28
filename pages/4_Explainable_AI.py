"""Explainable AI (XAI) page using real model forward passes only."""

from __future__ import annotations

import streamlit as st

from src.config import AGE_DEFAULT, AGE_MAX, AGE_MIN, CATEGORY_OPTIONS, CLASS_NAMES, LABEL_DISPLAY
from src.explainability import (
    explain_bert_with_lime,
    explain_with_perturbation,
    is_lime_installed,
)
from src.model_loader import get_available_models
from src.ui import render_page_header
from src.visualization import plot_feature_contributions

render_page_header(
    title="Explainable AI",
    subtitle=(
        "Inspect local feature sensitivity for an individual student profile using live forward "
        "passes through the loaded model. No fabricated SHAP or importance values are used."
    ),
    eyebrow="INTERPRETABILITY",
)

bundles = get_available_models()
available_names = [name for name, b in bundles.items() if b.available]

if not available_names:
    st.error("No loaded model is available for Explainable AI analysis.")
    st.stop()

defaults = st.session_state.get(
    "student_input",
    {
        "Student Age": AGE_DEFAULT,
        "Student year": "Year 10",
        "Education Type": "IB",
        "Father Degree": "Bachelor",
        "Mother Degree": "Master",
    },
)

c_left, c_right = st.columns([1, 1.35], gap="large")

with c_left:
    with st.form("xai_form"):
        st.markdown("##### Student Profile")
        age = st.number_input("Student Age", AGE_MIN, AGE_MAX, int(defaults["Student Age"]), step=1)
        year = st.selectbox(
            "Student Year",
            CATEGORY_OPTIONS["Student year"],
            index=CATEGORY_OPTIONS["Student year"].index(defaults["Student year"]),
        )
        edu = st.selectbox(
            "Education Type",
            CATEGORY_OPTIONS["Education Type"],
            index=CATEGORY_OPTIONS["Education Type"].index(defaults["Education Type"]),
        )
        father = st.selectbox(
            "Father's Degree",
            CATEGORY_OPTIONS["Father Degree"],
            index=CATEGORY_OPTIONS["Father Degree"].index(defaults["Father Degree"]),
        )
        mother = st.selectbox(
            "Mother's Degree",
            CATEGORY_OPTIONS["Mother Degree"],
            index=CATEGORY_OPTIONS["Mother Degree"].index(defaults["Mother Degree"]),
        )

        model_name = st.selectbox("Model", options=available_names, index=0)

        target_choice = st.selectbox(
            "Explain Target Class",
            options=["Predicted Class (Auto)"] + [LABEL_DISPLAY[c] for c in CLASS_NAMES],
            index=0,
        )

        methods = ["Exact Feature Perturbation (Counterfactual Sensitivity)"]
        if model_name == "BERT" and is_lime_installed():
            methods.append("LIME TextExplainer (Segment-Level)")
        method_choice = st.selectbox("Explanation Method", options=methods)

        if not is_lime_installed():
            st.caption(
                "Optional package `lime` is not installed. Exact Feature Perturbation is active "
                "using real model inference across every valid category alternative."
            )

        run_btn = st.form_submit_button("Compute Local Explanation", type="primary", use_container_width=True)

with c_right:
    if run_btn:
        raw_input = {
            "Student Age": age,
            "Student year": year,
            "Father Degree": father,
            "Mother Degree": mother,
            "Education Type": edu,
        }
        st.session_state["student_input"] = raw_input

        target_id = None
        if target_choice != "Predicted Class (Auto)":
            for idx, cls_name in enumerate(CLASS_NAMES):
                if LABEL_DISPLAY[cls_name] == target_choice:
                    target_id = idx
                    break

        with st.spinner("Running live perturbation passes..."):
            try:
                if method_choice.startswith("LIME"):
                    exp = explain_bert_with_lime(raw_input, bundles[model_name], target_class_id=target_id)
                else:
                    exp = explain_with_perturbation(raw_input, bundles[model_name], target_class_id=target_id)
                st.session_state["last_explanation"] = exp
            except Exception as exc:
                st.error(f"Could not compute explanation: {exc}")

    exp = st.session_state.get("last_explanation")
    if exp is None:
        st.markdown(
            """
            <div class="ep-panel" style="text-align:center; padding:48px 24px;">
                <div class="ep-panel-title">No Explanation Computed Yet</div>
                <p style="color:#5C6B7E; font-size:13.5px; max-width:390px; margin:0 auto;">
                    Click <strong>Compute Local Explanation</strong> to run real sensitivity tests
                    against the selected model artifact and visualize how each attribute shifts
                    the predicted class score.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif not exp.available:
        st.warning(exp.notes)
    else:
        st.markdown(
            f"""
            <div class="ep-kpi-card" style="margin-bottom:14px;">
                <div class="ep-kpi-label">{exp.method} · {exp.model_name}</div>
                <div style="font-size:18px; font-weight:700; color:#142B4A;">
                    Target: {LABEL_DISPLAY.get(exp.target_class, exp.target_class)}
                    &nbsp;·&nbsp; Base score: {exp.base_probability * 100:.2f}%
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.plotly_chart(
            plot_feature_contributions(exp.contributions, exp.target_class),
            use_container_width=True,
        )

        pos_df = exp.contributions[exp.contributions["mean_delta"] > 1e-6]
        neg_df = exp.contributions[exp.contributions["mean_delta"] < -1e-6]
        cp, cn = st.columns(2)
        with cp:
            st.markdown("**Factors Increasing Score**")
            if pos_df.empty:
                st.caption("No feature raised the score relative to alternatives.")
            else:
                for _, r in pos_df.iterrows():
                    st.markdown(f"- `{r['feature']} = {r['value']}` ({r['mean_delta'] * 100:+.3f} pp)")
        with cn:
            st.markdown("**Factors Decreasing Score**")
            if neg_df.empty:
                st.caption("No feature lowered the score relative to alternatives.")
            else:
                for _, r in neg_df.iterrows():
                    st.markdown(f"- `{r['feature']} = {r['value']}` ({r['mean_delta'] * 100:+.3f} pp)")

        display_tbl = exp.contributions.copy()
        display_tbl["mean_delta"] = display_tbl["mean_delta"].map(lambda v: f"{v * 100:+.4f} pp")
        display_tbl["min_delta"] = display_tbl["min_delta"].map(lambda v: f"{v * 100:+.4f} pp")
        display_tbl["max_delta"] = display_tbl["max_delta"].map(lambda v: f"{v * 100:+.4f} pp")
        display_tbl = display_tbl.rename(
            columns={
                "feature": "Feature",
                "value": "Current Value",
                "mean_delta": "Mean Delta",
                "min_delta": "Min Delta",
                "max_delta": "Max Delta",
                "impact": "Direction",
                "n_variants": "Variants Tested",
            }
        )
        st.dataframe(display_tbl, use_container_width=True, hide_index=True)

        st.markdown(f'<div class="ep-disclaimer"><strong>Methodology Note:</strong> {exp.notes}</div>', unsafe_allow_html=True)
