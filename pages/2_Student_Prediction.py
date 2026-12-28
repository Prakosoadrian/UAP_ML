"""Interactive Student Academic Prediction & Classification page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import (
    AGE_DEFAULT,
    AGE_MAX,
    AGE_MIN,
    CATEGORY_OPTIONS,
    DISCLAIMER_TEXT,
    LABEL_DISPLAY,
    SCENARIO_C_CATEGORY_OPTIONS,
    SUBJECT_COLUMNS_TARGET_ONLY,
)
from src.model_loader import get_available_models, load_lstm_scenario_c_model
from src.prediction import run_prediction, run_scenario_c_classification
from src.ui import render_page_header
from src.visualization import plot_probability_distribution

MODE_PREDICTION = "Academic Prediction — Original LSTM / BERT"
MODE_CLASSIFICATION = "Academic Classification — Optimized LSTM Scenario C"

render_page_header(
    title="Student Prediction",
    subtitle=(
        "Choose between independent demographic-based Academic Prediction (Original LSTM / BERT) "
        "and Target-Derived Academic Classification (Optimized LSTM Scenario C using all 10 subject scores)."
    ),
    eyebrow="INFERENCE",
)

mode = st.radio(
    "Select Analysis Mode",
    options=[MODE_PREDICTION, MODE_CLASSIFICATION],
    horizontal=True,
    help=(
        "Academic Prediction uses only 5 demographic features. "
        "Academic Classification (Scenario C) uses all 10 subjects that also define the target tertiles."
    ),
)

st.markdown("")

if mode == MODE_CLASSIFICATION:
    sc_bundle = load_lstm_scenario_c_model()
    st.warning(
        "**Target-Derived Classification Notice (Phase 10 Scenario C):** "
        "The **95.91% Accuracy / 95.90% Macro F1** score comes from classifying performance using "
        "`Subject_1`–`Subject_10` — the exact same scores averaged to define the tertile target. "
        "This is **Academic Classification**, **NOT** independent prediction, and must not be "
        "compared directly against Original LSTM / BERT Academic Prediction metrics."
    )

    if not sc_bundle.available:
        st.error(f"Scenario C LSTM model is currently unavailable: {sc_bundle.error_message}")
        st.stop()

    defaults_c = st.session_state.get(
        "scenario_c_input",
        {
            "Student Age": AGE_DEFAULT,
            "Student year": "Year 10",
            "Education Type": "IB",
            "Father Degree": "Bachelor",
            "Mother Degree": "Master",
            **{f"Subject_{i}": 75.0 for i in range(1, 11)},
        },
    )

    col_form, col_result = st.columns([1.15, 1.05], gap="large")
    with col_form:
        with st.form("scenario_c_form"):
            st.markdown("##### A. Student Information")
            c_age, c_year = st.columns(2)
            with c_age:
                age_c = st.number_input("Student Age", AGE_MIN, AGE_MAX, int(defaults_c["Student Age"]), step=1)
            with c_year:
                year_c = st.selectbox(
                    "Student Year",
                    SCENARIO_C_CATEGORY_OPTIONS["Student year"],
                    index=SCENARIO_C_CATEGORY_OPTIONS["Student year"].index(defaults_c["Student year"]),
                )
            edu_c = st.selectbox(
                "Education Type",
                SCENARIO_C_CATEGORY_OPTIONS["Education Type"],
                index=SCENARIO_C_CATEGORY_OPTIONS["Education Type"].index(defaults_c["Education Type"]),
            )

            st.markdown("##### B. Family Education Background")
            c_fat, c_mot = st.columns(2)
            with c_fat:
                fat_c = st.selectbox(
                    "Father's Education Degree",
                    SCENARIO_C_CATEGORY_OPTIONS["Father Degree"],
                    index=SCENARIO_C_CATEGORY_OPTIONS["Father Degree"].index(defaults_c["Father Degree"]),
                )
            with c_mot:
                mot_c = st.selectbox(
                    "Mother's Education Degree",
                    SCENARIO_C_CATEGORY_OPTIONS["Mother Degree"],
                    index=SCENARIO_C_CATEGORY_OPTIONS["Mother Degree"].index(defaults_c["Mother Degree"]),
                )

            st.markdown("##### C. Subject Scores (Subject_1 – Subject_10)")
            subj_values: dict[str, float] = {}
            s_cols_a = st.columns(5)
            for idx in range(5):
                cname = f"Subject_{idx + 1}"
                with s_cols_a[idx]:
                    subj_values[cname] = st.number_input(
                        f"Subj {idx + 1}",
                        min_value=0.0,
                        max_value=100.0,
                        value=float(defaults_c.get(cname, 75.0)),
                        step=1.0,
                        key=f"sc_c_{cname}",
                    )
            s_cols_b = st.columns(5)
            for idx in range(5, 10):
                cname = f"Subject_{idx + 1}"
                with s_cols_b[idx - 5]:
                    subj_values[cname] = st.number_input(
                        f"Subj {idx + 1}",
                        min_value=0.0,
                        max_value=100.0,
                        value=float(defaults_c.get(cname, 75.0)),
                        step=1.0,
                        key=f"sc_c_{cname}",
                    )

            submitted_c = st.form_submit_button(
                "Classify Academic Performance (Scenario C)",
                type="primary",
                use_container_width=True,
            )

        if submitted_c:
            raw_c = {
                "Student Age": age_c,
                "Student year": year_c,
                "Father Degree": fat_c,
                "Mother Degree": mot_c,
                "Education Type": edu_c,
                **subj_values,
            }
            st.session_state["scenario_c_input"] = raw_c
            with st.spinner("Running Optimized LSTM (Scenario C) classification..."):
                try:
                    st.session_state["last_scenario_c_result"] = run_scenario_c_classification(raw_c, sc_bundle)
                except Exception as exc:
                    st.error(f"Classification could not be completed: {exc}")

    with col_result:
        res_c = st.session_state.get("last_scenario_c_result")
        if res_c is None:
            st.markdown(
                """
                <div class="ep-panel" style="text-align:center; padding:48px 24px;">
                    <div class="ep-panel-title">Ready for Classification</div>
                    <p style="color:#5C6B7E; font-size:13.5px; max-width:380px; margin:0 auto;">
                        Enter demographic attributes and all 10 subject scores on the left, then click
                        <strong>Classify Academic Performance (Scenario C)</strong>.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            display_cls = LABEL_DISPLAY.get(res_c.predicted_label, res_c.predicted_label)
            st.markdown(
                f"""
                <div class="ep-result-card class-{res_c.predicted_label}">
                    <div class="ep-result-label">Academic Classification — {res_c.model_name} (Target-Derived)</div>
                    <div class="ep-result-class">{display_cls}</div>
                    <div class="ep-result-meta">
                        Confidence (raw softmax): <strong>{res_c.max_probability * 100:.2f}%</strong>
                        &nbsp;·&nbsp; Label ID: <code>{res_c.predicted_id}</code>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.plotly_chart(plot_probability_distribution(res_c.probabilities), use_container_width=True)
            prob_df = pd.DataFrame(
                [
                    {
                        "Class": LABEL_DISPLAY.get(cls, cls),
                        "Original Label": cls,
                        "Probability": f"{score * 100:.2f}%",
                    }
                    for cls, score in res_c.probabilities.items()
                ]
            )
            st.dataframe(prob_df, use_container_width=True, hide_index=True)
            with st.expander("Model Reference & Limitation Note"):
                st.markdown(
                    "- **Model**: `scenario_C_full_academic_lstm.keras` (`input shape: (batch, 28, 1)`)\n"
                    "- **Scenario C Test Metrics**: Accuracy `95.91%` · Macro F1 `95.90%` (`n = 10,000`, target-derived)\n"
                    "- **Mean of Entered Subjects**: "
                    f"`{sum(res_c.raw_input[s] for s in SUBJECT_COLUMNS_TARGET_ONLY) / 10:.2f}`"
                )
                st.caption(res_c.note)
            st.markdown(
                f'<div class="ep-disclaimer"><strong>Disclaimer:</strong> {res_c.note}</div>',
                unsafe_allow_html=True,
            )
    st.stop()

# ---------------------------------------------------------------------
# MODE 1: Original Academic Prediction (Original LSTM / BERT, 5 features)
# ---------------------------------------------------------------------
bundles = get_available_models()
available_names = [name for name, b in bundles.items() if b.available]
unavailable_items = [(name, b.error_message) for name, b in bundles.items() if not b.available]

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

if unavailable_items:
    with st.expander("Unavailable Model Runtime Notices", expanded=False):
        for name, err in unavailable_items:
            st.warning(f"**{name}**: {err}")

if not available_names:
    st.error("No prediction models are currently available. Check artifact paths and dependencies.")
    st.stop()

col_form, col_result = st.columns([1.05, 1.15], gap="large")

with col_form:
    with st.form("prediction_form"):
        st.markdown("##### A. Student Information")
        c_age, c_year = st.columns(2)
        with c_age:
            student_age = st.number_input(
                "Student Age",
                min_value=AGE_MIN,
                max_value=AGE_MAX,
                value=int(defaults["Student Age"]),
                step=1,
                help="Numeric age in years. Training preprocessor mean is approximately 16.0.",
            )
        with c_year:
            student_year = st.selectbox(
                "Student Year",
                options=CATEGORY_OPTIONS["Student year"],
                index=CATEGORY_OPTIONS["Student year"].index(defaults["Student year"]),
                help="Grade / academic year matching the original dataset categories.",
            )

        education_type = st.selectbox(
            "Education Type",
            options=CATEGORY_OPTIONS["Education Type"],
            index=CATEGORY_OPTIONS["Education Type"].index(defaults["Education Type"]),
            help="Curriculum track recorded in the Education in Egypt dataset.",
        )

        st.markdown("##### B. Family Education Background")
        c_fat, c_mot = st.columns(2)
        with c_fat:
            father_degree = st.selectbox(
                "Father's Education Degree",
                options=CATEGORY_OPTIONS["Father Degree"],
                index=CATEGORY_OPTIONS["Father Degree"].index(defaults["Father Degree"]),
                help="Highest completed degree of the student's father.",
            )
        with c_mot:
            mother_degree = st.selectbox(
                "Mother's Education Degree",
                options=CATEGORY_OPTIONS["Mother Degree"],
                index=CATEGORY_OPTIONS["Mother Degree"].index(defaults["Mother Degree"]),
                help="Highest completed degree of the student's mother.",
            )

        st.markdown("##### C. Model Selection")
        selected_model = st.selectbox(
            "Inference Model",
            options=available_names,
            index=0,
            help="Only models that loaded successfully without errors are selectable.",
        )

        st.caption(
            "Note: Subject_1 to Subject_10 are intentionally excluded in Academic Prediction mode "
            "because the original LSTM and BERT artifacts were trained exclusively on the 5 features above."
        )

        submitted = st.form_submit_button(
            "Analyze Academic Performance",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        raw_input = {
            "Student Age": student_age,
            "Student year": student_year,
            "Father Degree": father_degree,
            "Mother Degree": mother_degree,
            "Education Type": education_type,
        }
        st.session_state["student_input"] = raw_input
        st.session_state["selected_model"] = selected_model

        with st.spinner(f"Running {selected_model} inference..."):
            try:
                result = run_prediction(raw_input, bundles[selected_model])
                st.session_state["last_prediction"] = result
            except Exception as exc:
                st.error(f"Prediction could not be completed: {exc}")

with col_result:
    result = st.session_state.get("last_prediction")
    if result is None:
        st.markdown(
            """
            <div class="ep-panel" style="text-align:center; padding:48px 24px;">
                <div class="ep-panel-title">Ready for Analysis</div>
                <p style="color:#5C6B7E; font-size:13.5px; max-width:380px; margin:0 auto;">
                    Complete the student profile on the left and click
                    <strong>Analyze Academic Performance</strong> to generate a live prediction
                    from the loaded artifact.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        display_cls = LABEL_DISPLAY.get(result.predicted_label, result.predicted_label)
        st.markdown(
            f"""
            <div class="ep-result-card class-{result.predicted_label}">
                <div class="ep-result-label">Predicted Academic Performance Tier ({result.model_name})</div>
                <div class="ep-result-class">{display_cls}</div>
                <div class="ep-result-meta">
                    Raw softmax score: <strong>{result.max_probability * 100:.2f}%</strong>
                    &nbsp;·&nbsp; Label ID: <code>{result.predicted_id}</code>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.plotly_chart(
            plot_probability_distribution(result.probabilities),
            use_container_width=True,
        )

        prob_df = pd.DataFrame(
            [
                {
                    "Class": LABEL_DISPLAY.get(cls, cls),
                    "Original Label": cls,
                    "Raw Softmax Score": f"{score * 100:.2f}%",
                }
                for cls, score in result.probabilities.items()
            ]
        )
        st.dataframe(prob_df, use_container_width=True, hide_index=True)

        with st.expander("Serialized Model Input & Technical Note"):
            st.code(result.serialized_input, language="text")
            st.caption(result.note)

        st.markdown(
            f'<div class="ep-disclaimer"><strong>Disclaimer:</strong> {DISCLAIMER_TEXT}</div>',
            unsafe_allow_html=True,
        )
