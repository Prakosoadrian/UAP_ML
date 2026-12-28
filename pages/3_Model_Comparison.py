"""Model Comparison page using verified metrics.json and model_comparison.csv."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.evaluation import (
    BASELINE_THREE_CLASS,
    METRIC_LABELS,
    generate_honest_comparison_insights,
    get_best_model_by_metric,
    load_metrics_json,
    load_model_comparison_df,
)
from src.signal_audit import load_cv_results, load_permutation_tests
from src.ui import render_kpi_card, render_page_header
from src.visualization import (
    plot_cv_accuracy_errorbars,
    plot_model_comparison_grouped,
    plot_single_metric_comparison,
)

render_page_header(
    title="Model Comparison",
    subtitle=(
        "Side-by-side evaluation of existing saved artifacts (BERT & LSTM) clearly separated "
        "from isolated cross-validation optimization experiments."
    ),
    eyebrow="BENCHMARK",
)

st.markdown("### 1. Existing Model Artifacts (Saved Production Reference)")
st.caption(
    "Exact metrics loaded strictly from `academic_performance_artifacts/.../model_comparison.csv` "
    "and `metrics.json`. These artifacts have NOT been replaced or retrained."
)

df = load_model_comparison_df()
metrics_json = load_metrics_json()

if df.empty:
    st.error("No model evaluation file found (`model_comparison.csv` / `metrics.json`).")
    st.stop()

# Metric selector for honest, criterion-dependent ranking
metric_choice = st.selectbox(
    "Rank models by evaluation metric",
    options=list(METRIC_LABELS.keys()),
    format_func=lambda k: METRIC_LABELS[k],
    index=3,  # F1 Macro
    help="Select the evaluation criterion to inspect which model scores highest on that specific metric.",
)

best_entry = get_best_model_by_metric(df, metric_choice)
c1, c2, c3 = st.columns(3)
with c1:
    render_kpi_card(
        f"Highest {METRIC_LABELS[metric_choice]}",
        best_entry[0] if best_entry else "N/A",
        f"Score: {best_entry[1]:.6f}" if best_entry else "",
    )
with c2:
    render_kpi_card(
        "Recorded F1 Leader",
        str(metrics_json.get("best_model_by_macro_f1", "N/A")),
        "From metrics.json (`best_model_by_macro_f1`)",
    )
with c3:
    render_kpi_card(
        "Random Baseline (3 Classes)",
        f"{BASELINE_THREE_CLASS:.4f}",
        f"{BASELINE_THREE_CLASS * 100:.2f}% balanced accuracy reference",
    )

st.markdown("")
st.plotly_chart(plot_model_comparison_grouped(df), use_container_width=True)

st.markdown("#### Individual Metric Breakdown")
cols = st.columns(4)
for col, metric_col in zip(cols, METRIC_LABELS.keys()):
    if metric_col in df.columns:
        with col:
            st.plotly_chart(
                plot_single_metric_comparison(df, metric_col),
                use_container_width=True,
            )

st.markdown("#### Exact Evaluation Table")
display_df = df.rename(columns={"model": "Model", **METRIC_LABELS}).copy()
for col_name in METRIC_LABELS.values():
    if col_name in display_df.columns:
        display_df[col_name] = display_df[col_name].map(lambda x: f"{float(x):.6f}")
st.dataframe(display_df, use_container_width=True, hide_index=True)

st.markdown("#### Interpretation")
for line in generate_honest_comparison_insights(df):
    st.markdown(f"- {line}")

st.info(
    "**Confusion Matrix Status:** Confusion matrix artifacts were not exported alongside the saved "
    "models, so none are displayed or fabricated here. Export `y_true` and `y_pred` arrays from "
    "the training notebook to add exact confusion matrices."
)

with st.expander("Recommended Accuracy Improvement Experiments (Future Work)"):
    st.markdown(
        """
        These experiments should be evaluated strictly on the **validation set** (never the test set)
        in a separate pipeline without silently replacing the saved LSTM and BERT artifacts:

        - **Hyperparameter Tuning**: Learning rate, batch size, epochs, dropout, hidden units, and optimizer.
        - **Tabular Baselines**: Compare against Random Forest, XGBoost, CatBoost, or `HistGradientBoostingClassifier`.
        - **Feature & Target Analysis**: Inspect whether demographic features alone carry measurable signal for Subject_1–Subject_10 averages, and explore adding prior exam scores when legitimately available at inference time.
        - **Ensembling**: Only consider ensembling if cross-validation demonstrates consistent macro-F1 improvement over individual models.
        """
    )

st.markdown("---")
st.markdown("### 2. Optimization Experiments (Separate)")
st.caption(
    "Isolated 5-fold Stratified Cross-Validation results loaded from "
    "`experiments/model_optimization/cv_results.csv`. Kept strictly separate from the "
    "saved BERT and LSTM artifacts above."
)

cv_df = load_cv_results()
perm_data = load_permutation_tests()

if cv_df.empty:
    st.markdown(
        """
        <div class="ep-panel" style="text-align:center; padding:32px 20px;">
            <div class="ep-panel-title">No Separate Optimization Experiment Results Found</div>
            <p style="color:#5C6B7E; font-size:13px; margin:0;">
                Run <code>python experiments/model_optimization/run_audit_and_optimization.py</code>
                to generate <code>cv_results.csv</code> and <code>permutation_tests.json</code>.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    exp_sets = sorted(cv_df["feature_set"].unique().tolist())
    selected_exp_set = st.selectbox(
        "Filter Optimization Experiment by Feature Set",
        options=exp_sets,
        key="mc_exp_set",
    )
    sub_exp = cv_df[cv_df["feature_set"] == selected_exp_set].reset_index(drop=True)

    st.plotly_chart(
        plot_cv_accuracy_errorbars(
            sub_exp,
            title=f"Optimization Experiments — 5-Fold CV Accuracy (Mean ± Std) [{selected_exp_set}]",
        ),
        use_container_width=True,
    )

    exp_tbl = pd.DataFrame(
        {
            "Experiment Group": ["Optimization (5-Fold CV)"] * len(sub_exp),
            "Model": sub_exp["model"],
            "Accuracy (Mean ± Std)": [
                f"{r['accuracy_mean']:.4f} ± {r['accuracy_std']:.4f}" for _, r in sub_exp.iterrows()
            ],
            "Precision Macro": [
                f"{r['precision_macro_mean']:.4f} ± {r['precision_macro_std']:.4f}" for _, r in sub_exp.iterrows()
            ],
            "Recall Macro": [
                f"{r['recall_macro_mean']:.4f} ± {r['recall_macro_std']:.4f}" for _, r in sub_exp.iterrows()
            ],
            "F1 Macro": [
                f"{r['f1_macro_mean']:.4f} ± {r['f1_macro_std']:.4f}" for _, r in sub_exp.iterrows()
            ],
        }
    )
    st.dataframe(exp_tbl, use_container_width=True, hide_index=True)

    if perm_data and selected_exp_set in perm_data:
        pinfo = perm_data[selected_exp_set]
        sig_label = "Statistically significant (p < 0.05)" if pinfo.get("significant_at_0_05") else "NOT statistically significant (p >= 0.05)"
        st.warning(
            f"**Permutation Test ({selected_exp_set}):** Best candidate `{pinfo.get('best_model')}` "
            f"achieved observed CV accuracy `{float(pinfo.get('observed_cv_accuracy', 0)):.5f}` with "
            f"`p = {float(pinfo.get('p_value', 1)):.4f}` — **{sig_label}**. "
            "Original BERT and LSTM artifacts remain unchanged."
        )
