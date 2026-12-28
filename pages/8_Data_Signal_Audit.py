"""Data Signal Audit page reading actual experimental results from experiments/model_optimization/."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.evaluation import BASELINE_THREE_CLASS
from src.signal_audit import (
    EXPERIMENTS_DIR,
    get_raw_column_count,
    load_confusion_matrices,
    load_correlation_matrix,
    load_cv_results,
    load_data_signal_audit,
    load_permutation_tests,
)
from src.ui import render_kpi_card, render_page_header
from src.visualization import (
    plot_category_distribution,
    plot_confusion_matrix_heatmap,
    plot_correlation_heatmap,
    plot_cv_accuracy_errorbars,
    plot_mutual_info_bar,
)

render_page_header(
    title="Data Signal Audit",
    subtitle=(
        "Statistical audit of the Education in Egypt dataset and isolated 5-fold cross-validation "
        "experiments. All figures are loaded strictly from experiments/model_optimization/."
    ),
    eyebrow="SIGNAL AUDIT",
)

audit = load_data_signal_audit()
corr_df = load_correlation_matrix()
cv_df = load_cv_results()
cm_payload = load_confusion_matrices()
perm_data = load_permutation_tests()

if audit is None:
    st.markdown(
        f"""
        <div class="ep-panel" style="text-align:center; padding:48px 24px;">
            <div class="ep-panel-title">Experiment Audit Files Not Found</div>
            <p style="color:#5C6B7E; font-size:13.5px; max-width:520px; margin:0 auto;">
                Run <code>python experiments/model_optimization/run_audit_and_optimization.py</code>
                to generate real audit artifacts inside <code>{EXPERIMENTS_DIR.name}/</code>.
                No placeholder data is displayed.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()

# ------------------------------------------------------------------
# 1. Dataset Overview
# ------------------------------------------------------------------
st.markdown("#### 1. Dataset Overview")
raw_rows = int(audit.get("rows", 0))
raw_cols = get_raw_column_count(audit)
dup_rows = int(audit.get("duplicate_rows", 0))
missing_summary = audit.get("missing_summary", {})
total_missing = sum(int(v.get("missing_count", 0)) for v in missing_summary.values())

k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card("Rows", f"{raw_rows:,}", "Education in Egypt dataset")
with k2:
    render_kpi_card("Raw Columns", str(raw_cols), "10 subjects + 5 demo + Name")
with k3:
    render_kpi_card("Missing Cells", f"{total_missing:,}", "Concentrated in parental degrees")
with k4:
    render_kpi_card("Duplicate Rows", f"{dup_rows:,}", "Exact duplicate check")

ov_left, ov_right = st.columns([1.2, 1])
with ov_left:
    missing_rows = [
        {
            "Column": col,
            "Missing Count": int(info.get("missing_count", 0)),
            "Missing (%)": f"{float(info.get('missing_pct', 0.0)):.2f}%",
        }
        for col, info in missing_summary.items()
    ]
    st.markdown("**Missing Value Breakdown**")
    st.dataframe(pd.DataFrame(missing_rows), use_container_width=True, hide_index=True, height=280)

with ov_right:
    target_audit = audit.get("target_construction_audit", {})
    target_dist = target_audit.get("target_all_distribution", {})
    if target_dist:
        target_series = pd.Series(
            [cls for cls, cnt in target_dist.items() for _ in range(int(cnt))]
        )
        st.plotly_chart(
            plot_category_distribution(target_series, "Balanced Target Tertiles (Subject_1–10 Mean)"),
            use_container_width=True,
        )
    st.caption(
        f"Leakage check on saved artifacts: "
        f"`leakage_detected = {target_audit.get('leakage_detected_in_saved_artifacts', False)}`. "
        f"Because classes are balanced tertiles, SMOTE/class weighting is unnecessary."
    )

with st.expander("Subject_1–Subject_10 Summary Statistics"):
    subj_stats = audit.get("subject_stats", {})
    if subj_stats:
        st.dataframe(pd.DataFrame(subj_stats).T, use_container_width=True)

# ------------------------------------------------------------------
# 2. Correlation Analysis
# ------------------------------------------------------------------
st.markdown("#### 2. Correlation Analysis")
corrs = audit.get("correlations", {})
cc1, cc2, cc3, cc4 = st.columns(4)
with cc1:
    render_kpi_card("Age vs Avg (1–10)", f"{corrs.get('pearson_age_vs_avg_all', 0):.5f}", f"p = {corrs.get('p_age_vs_avg_all', 'N/A')}")
with cc2:
    render_kpi_card("Avg (1–5) vs Avg (6–10)", f"{corrs.get('pearson_avg_1_5_vs_avg_6_10', 0):.5f}", f"p = {corrs.get('p_avg_1_5_vs_avg_6_10', 'N/A')}")
with cc3:
    render_kpi_card("Max |r| Subject Pair", f"{corrs.get('max_abs_subject_pair_corr', 0):.5f}", "Highest off-diagonal |r|")
with cc4:
    render_kpi_card("Mean |r| Subject Pairs", f"{corrs.get('mean_abs_subject_pair_corr', 0):.5f}", "Average off-diagonal |r|")

if not corr_df.empty:
    st.plotly_chart(
        plot_correlation_heatmap(corr_df, title="Pearson Correlation Heatmap (Subjects 1–10 & Student Age)"),
        use_container_width=True,
    )
else:
    st.info("`correlation_matrix.csv` not found in `experiments/model_optimization/`.")

# ------------------------------------------------------------------
# 3. Feature-Target Association
# ------------------------------------------------------------------
st.markdown("#### 3. Feature–Target Association & Effect Size")
assoc = audit.get("feature_target_tests", {})
if assoc:
    assoc_rows = []
    for feat, vals in assoc.items():
        assoc_rows.append(
            {
                "Feature": feat,
                "Chi-Square": f"{vals['chi2']:.4f}",
                "Chi2 p-value": f"{vals['chi2_p_value']:.4f}",
                "Cramer's V": f"{vals['cramers_v']:.5f}",
                "ANOVA F": f"{vals['anova_f']:.4f}",
                "ANOVA p-value": f"{vals['anova_p_value']:.4f}",
                "Eta Squared": f"{vals['eta_squared']:.6f}",
            }
        )
    st.dataframe(pd.DataFrame(assoc_rows), use_container_width=True, hide_index=True)

mi_demo = audit.get("mutual_information_demo_vs_target_all", {})
mi_acad = audit.get("mutual_information_acad_vs_target_6_10", {})
ml, mr = st.columns(2)
with ml:
    if mi_demo:
        st.plotly_chart(
            plot_mutual_info_bar(mi_demo, "Mutual Information (Demo → Target Subject_1–10)"),
            use_container_width=True,
        )
with mr:
    if mi_acad:
        st.plotly_chart(
            plot_mutual_info_bar(mi_acad, "Mutual Information (Demo + Subject_1–5 → Target 6–10)"),
            use_container_width=True,
        )

# ------------------------------------------------------------------
# 4. Model Benchmark (Cross-Validation)
# ------------------------------------------------------------------
st.markdown("#### 4. Model Benchmark (Identical 5-Fold Stratified CV)")
if cv_df.empty:
    st.info("`cv_results.csv` not found in `experiments/model_optimization/`.")
else:
    feature_sets = sorted(cv_df["feature_set"].unique().tolist())
    chosen_set = st.selectbox("Select Feature Set", options=feature_sets, key="audit_fset")
    sub_cv = cv_df[cv_df["feature_set"] == chosen_set].reset_index(drop=True)

    st.plotly_chart(
        plot_cv_accuracy_errorbars(
            sub_cv,
            title=f"5-Fold CV Accuracy (Mean ± Std) — {chosen_set}",
        ),
        use_container_width=True,
    )

    tbl = pd.DataFrame(
        {
            "Model": sub_cv["model"],
            "Accuracy (Mean ± Std)": [
                f"{r['accuracy_mean']:.4f} ± {r['accuracy_std']:.4f}" for _, r in sub_cv.iterrows()
            ],
            "Precision Macro": [
                f"{r['precision_macro_mean']:.4f} ± {r['precision_macro_std']:.4f}" for _, r in sub_cv.iterrows()
            ],
            "Recall Macro": [
                f"{r['recall_macro_mean']:.4f} ± {r['recall_macro_std']:.4f}" for _, r in sub_cv.iterrows()
            ],
            "F1 Macro": [
                f"{r['f1_macro_mean']:.4f} ± {r['f1_macro_std']:.4f}" for _, r in sub_cv.iterrows()
            ],
        }
    )
    st.dataframe(tbl, use_container_width=True, hide_index=True)

    if cm_payload and "matrices" in cm_payload:
        model_choice_cm = st.selectbox(
            "Inspect Out-of-Fold Confusion Matrix",
            options=sub_cv["model"].tolist(),
            key="audit_cm_model",
        )
        cm_key = f"{chosen_set}__{model_choice_cm}"
        if cm_key in cm_payload["matrices"]:
            st.plotly_chart(
                plot_confusion_matrix_heatmap(
                    cm_payload["matrices"][cm_key],
                    cm_payload.get("labels", ["Rendah", "Sedang", "Tinggi"]),
                    title=f"Out-of-Fold Confusion Matrix — {model_choice_cm}",
                ),
                use_container_width=True,
            )

# ------------------------------------------------------------------
# 5. Permutation Test
# ------------------------------------------------------------------
st.markdown("#### 5. Permutation Test Significance")
if perm_data:
    perm_rows = []
    for set_name, info in perm_data.items():
        sig = "Yes (p < 0.05)" if info.get("significant_at_0_05") else "No (p >= 0.05)"
        perm_rows.append(
            {
                "Feature Set": set_name,
                "Best Candidate": info.get("best_model", "N/A"),
                "Sample Size": f"{int(info.get('sample_size', 0)):,}",
                "Permutations": int(info.get("n_permutations", 0)),
                "Observed CV Accuracy": f"{float(info.get('observed_cv_accuracy', 0)):.5f}",
                "p-value": f"{float(info.get('p_value', 1)):.4f}",
                "Significant (α = 0.05)": sig,
            }
        )
    st.dataframe(pd.DataFrame(perm_rows), use_container_width=True, hide_index=True)
else:
    st.info("`permutation_tests.json` not found in `experiments/model_optimization/`.")

# ------------------------------------------------------------------
# 6. Statistical Conclusion
# ------------------------------------------------------------------
st.markdown("#### 6. Statistical Conclusion")
st.markdown(
    f"""
    <div class="ep-panel">
        <ul style="margin:0; padding-left:18px; line-height:1.65; color:#263445; font-size:13.8px;">
            <li><strong>Limited Predictive Signal:</strong> Across the tested demographic, parental education, and prior subject features, linear correlations, chi-square statistics, ANOVA effect sizes (η²), and mutual information estimates are all near zero.</li>
            <li><strong>Why Accuracy Clusters Near {BASELINE_THREE_CLASS * 100:.2f}%:</strong> On a balanced 3-class tertile target, a classifier lacking detectable predictive signal minimizes cross-entropy loss by hovering near the uniform baseline ({BASELINE_THREE_CLASS:.4f}).</li>
            <li><strong>Not Proof of Absolute Independence:</strong> Low Pearson correlation and non-significant univariate tests indicate that strong linear or tested marginal associations were not detected in this dataset — they do not mathematically prove absolute independence under every possible unobserved or nonlinear mechanism.</li>
            <li><strong>No Causal Claims:</strong> Statistical associations reported here reflect sample-level patterns only and must not be interpreted as causal effects on student academic outcomes.</li>
            <li><strong>Governance Decision:</strong> Because no tested classical model outperformed the baseline significantly in permutation testing, the original saved BERT and LSTM artifacts remain unchanged.</li>
        </ul>
    </div>
    """,
    unsafe_allow_html=True,
)
