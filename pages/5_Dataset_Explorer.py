"""Dataset Explorer supporting CSV upload and local file path (no dummy data)."""

from __future__ import annotations

import streamlit as st

from src.config import FEATURE_COLUMNS, SUBJECT_COLUMNS_TARGET_ONLY
from src.data_loader import (
    compute_dataset_summary,
    derive_performance_tertiles,
    get_default_dataset_path,
    load_dataset_from_path,
    load_dataset_from_upload,
)
from src.ui import render_kpi_card, render_page_header
from src.visualization import plot_category_distribution, plot_subject_distributions

render_page_header(
    title="Dataset Explorer",
    subtitle=(
        "Load the actual Education in Egypt CSV dataset via upload or local path to inspect "
        "records, missing values, score distributions, and tertile target balance."
    ),
    eyebrow="DATA EXPLORATION",
)

source_tab1, source_tab2 = st.tabs(["Upload CSV File", "Load from Local Path"])

df = st.session_state.get("explorer_df")
load_error = ""

with source_tab1:
    uploaded = st.file_uploader(
        "Upload Education in Egypt CSV",
        type=["csv"],
        help="File is processed in-memory for this session only and never persisted to disk.",
    )
    if uploaded is not None:
        loaded_df, load_error = load_dataset_from_upload(uploaded)
        if loaded_df is not None:
            df = loaded_df
            st.session_state["explorer_df"] = df
            st.session_state["explorer_source"] = uploaded.name

with source_tab2:
    path_input = st.text_input(
        "Local CSV path",
        value=get_default_dataset_path(),
        placeholder="e.g. data/egypt_education_dataset.csv",
        help="You can also set the EDUPREDICT_DATASET_PATH environment variable.",
    )
    if st.button("Load Dataset from Path"):
        loaded_df, load_error = load_dataset_from_path(path_input)
        if loaded_df is not None:
            df = loaded_df
            st.session_state["explorer_df"] = df
            st.session_state["explorer_source"] = path_input

if load_error:
    st.error(load_error)

if df is None:
    st.markdown(
        """
        <div class="ep-panel" style="text-align:center; padding:48px 24px; margin-top:16px;">
            <div class="ep-panel-title">No Dataset Loaded</div>
            <p style="color:#5C6B7E; font-size:13.5px; max-width:520px; margin:0 auto;">
                The raw <code>mohamedalabasy/education-in-egypt</code> CSV file is not bundled in
                this repository. Upload your CSV above or provide a local file path to explore
                distributions, summary statistics, and filtered exports. No synthetic placeholder
                data is shown here.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()

summary = compute_dataset_summary(df)
st.success(f"Loaded dataset: **{st.session_state.get('explorer_source', 'CSV')}** ({summary['rows']:,} rows)")

c1, c2, c3, c4 = st.columns(4)
with c1:
    render_kpi_card("Rows", f"{summary['rows']:,}")
with c2:
    render_kpi_card("Columns", str(summary["columns"]))
with c3:
    render_kpi_card("Missing Cells", f"{summary['total_missing']:,}")
with c4:
    render_kpi_card("Duplicate Rows", f"{summary['duplicate_rows']:,}")

st.markdown("#### Filter Records")
filtered = df.copy()
filter_cols = [c for c in ("Student year", "Education Type", "Father Degree", "Mother Degree") if c in filtered.columns]

if filter_cols:
    ui_cols = st.columns(len(filter_cols))
    for ucol, fcol in zip(ui_cols, filter_cols):
        options = sorted(filtered[fcol].dropna().astype(str).unique().tolist())
        selected = ucol.multiselect(fcol, options=options, default=[])
        if selected:
            filtered = filtered[filtered[fcol].astype(str).isin(selected)]

search_query = st.text_input("Search across visible text columns", value="")
if search_query.strip():
    mask = filtered.astype(str).apply(
        lambda col: col.str.contains(search_query.strip(), case=False, na=False)
    ).any(axis=1)
    filtered = filtered[mask]

st.caption(f"Showing {len(filtered):,} of {len(df):,} records.")
st.dataframe(filtered.head(500), use_container_width=True)

csv_bytes = filtered.to_csv(index=False).encode("utf-8")
st.download_button(
    "Download Filtered Data (CSV)",
    data=csv_bytes,
    file_name="edupredict_filtered_dataset.csv",
    mime="text/csv",
)

st.markdown("#### Distributions")
chart_left, chart_right = st.columns(2)
with chart_left:
    tertiles = derive_performance_tertiles(filtered)
    if tertiles is not None:
        st.plotly_chart(
            plot_category_distribution(tertiles, "Derived Target Tertiles (Subject_1–10 Mean)"),
            use_container_width=True,
        )
    elif "Education Type" in filtered.columns:
        st.plotly_chart(
            plot_category_distribution(filtered["Education Type"], "Education Type Distribution"),
            use_container_width=True,
        )

with chart_right:
    subj_cols = [c for c in SUBJECT_COLUMNS_TARGET_ONLY if c in filtered.columns]
    if subj_cols:
        chosen_subj = st.selectbox("Inspect Subject Column", options=subj_cols)
        st.plotly_chart(plot_subject_distributions(filtered, chosen_subj), use_container_width=True)
    else:
        num_cols = filtered.select_dtypes(include="number").columns.tolist()
        if num_cols:
            chosen_num = st.selectbox("Inspect Numeric Column", options=num_cols)
            st.plotly_chart(plot_subject_distributions(filtered, chosen_num), use_container_width=True)

tab_stats, tab_missing = st.tabs(["Statistical Summary", "Missing Value Analysis"])
with tab_stats:
    st.dataframe(filtered.describe(include="all").T, use_container_width=True)
with tab_missing:
    st.dataframe(summary["missing_df"], use_container_width=True, hide_index=True)

present_feats = [c for c in FEATURE_COLUMNS if c in df.columns]
if len(present_feats) < len(FEATURE_COLUMNS):
    missing_f = sorted(set(FEATURE_COLUMNS) - set(present_feats))
    st.warning(f"Note: Loaded CSV is missing expected model feature columns: {', '.join(missing_f)}")
