"""Plotly chart builders styled for the EduPredict AI design system."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.config import LABEL_COLORS, LABEL_DISPLAY, PALETTE
from src.evaluation import BASELINE_THREE_CLASS, METRIC_LABELS


def _apply_base_layout(fig: go.Figure, title: str = "", height: int = 340) -> go.Figure:
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(family="Inter, sans-serif", size=15, color=PALETTE["navy"]),
            x=0.0,
            xanchor="left",
        ),
        font=dict(family="Inter, sans-serif", size=12, color=PALETTE["text"]),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        margin=dict(l=20, r=20, t=48 if title else 20, b=24),
        hoverlabel=dict(bgcolor=PALETTE["navy"], font_color="#FFFFFF", font_size=12),
    )
    fig.update_xaxes(showgrid=False, linecolor=PALETTE["border"], tickfont=dict(color=PALETTE["muted"]))
    fig.update_yaxes(gridcolor="#EDF1F7", linecolor=PALETTE["border"], tickfont=dict(color=PALETTE["muted"]))
    return fig


def plot_probability_distribution(probabilities: dict[str, float]) -> go.Figure:
    """Horizontal bar chart of raw model output scores per class."""
    labels = list(probabilities.keys())
    display_labels = [LABEL_DISPLAY.get(lbl, lbl) for lbl in labels]
    values = [probabilities[lbl] * 100 for lbl in labels]
    colors = [LABEL_COLORS.get(lbl, PALETTE["blue"]) for lbl in labels]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=display_labels,
            orientation="h",
            marker=dict(color=colors, line=dict(width=0)),
            text=[f"{v:.2f}%" for v in values],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.update_xaxes(range=[0, max(105, max(values) * 1.18)], title="Score (%)", gridcolor="#EDF1F7", showgrid=True)
    fig.update_yaxes(title="", showgrid=False, categoryorder="array", categoryarray=display_labels)
    fig.add_vline(
        x=BASELINE_THREE_CLASS * 100,
        line_dash="dot",
        line_color=PALETTE["muted"],
        annotation_text="33.3% baseline",
        annotation_position="top right",
        annotation_font=dict(size=10, color=PALETTE["muted"]),
    )
    return _apply_base_layout(fig, title="Class Score Distribution (Raw Softmax)", height=260)


def plot_model_comparison_grouped(df: pd.DataFrame) -> go.Figure:
    """Grouped bar chart comparing all available metrics between LSTM and BERT."""
    metric_cols = [m for m in METRIC_LABELS.keys() if m in df.columns]
    fig = go.Figure()

    palette_map = {"BERT": PALETTE["blue"], "LSTM": PALETTE["navy"]}
    for _, row in df.iterrows():
        model_name = str(row["model"])
        y_vals = [float(row[m]) for m in metric_cols]
        fig.add_trace(
            go.Bar(
                name=model_name,
                x=[METRIC_LABELS[m] for m in metric_cols],
                y=y_vals,
                marker_color=palette_map.get(model_name, PALETTE["cyan"]),
                text=[f"{v:.4f}" for v in y_vals],
                textposition="outside",
                textfont=dict(size=11),
            )
        )

    fig.add_hline(
        y=BASELINE_THREE_CLASS,
        line_dash="dash",
        line_color=PALETTE["warning"],
        annotation_text="3-class random baseline (0.3333)",
        annotation_position="top right",
        annotation_font=dict(size=10, color=PALETTE["warning"]),
    )
    fig.update_layout(
        barmode="group",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_yaxes(range=[0, max(0.45, float(df[metric_cols].values.max()) * 1.25)], title="Score")
    return _apply_base_layout(fig, title="LSTM vs BERT Evaluation Metrics", height=360)


def plot_single_metric_comparison(df: pd.DataFrame, metric_col: str) -> go.Figure:
    """Compact bar chart comparing models on a single metric."""
    label = METRIC_LABELS.get(metric_col, metric_col)
    colors = [PALETTE["blue"] if str(m) == "BERT" else PALETTE["navy"] for m in df["model"]]
    vals = df[metric_col].astype(float).tolist()

    fig = go.Figure(
        go.Bar(
            x=df["model"].tolist(),
            y=vals,
            marker_color=colors,
            text=[f"{v:.4f}" for v in vals],
            textposition="outside",
            width=0.5,
        )
    )
    fig.add_hline(y=BASELINE_THREE_CLASS, line_dash="dot", line_color=PALETTE["warning"])
    fig.update_yaxes(range=[0, max(0.42, max(vals) * 1.28)])
    return _apply_base_layout(fig, title=label, height=250)


def plot_feature_contributions(contrib_df: pd.DataFrame, target_class: str) -> go.Figure:
    """Diverging bar chart showing real perturbation/LIME feature contributions."""
    df_sorted = contrib_df.sort_values("mean_delta", ascending=True)
    colors = [
        PALETTE["success"] if v >= 0 else PALETTE["danger"]
        for v in df_sorted["mean_delta"]
    ]
    labels = [f"{r['feature']} = {r['value']}" for _, r in df_sorted.iterrows()]

    fig = go.Figure(
        go.Bar(
            x=df_sorted["mean_delta"] * 100,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{v * 100:+.3f} pp" for v in df_sorted["mean_delta"]],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.add_vline(x=0, line_color=PALETTE["navy"], line_width=1)
    max_abs = max(0.05, float(df_sorted["mean_delta"].abs().max()) * 100)
    fig.update_xaxes(
        range=[-max_abs * 1.45, max_abs * 1.45],
        title=f"Mean Score Shift for '{LABEL_DISPLAY.get(target_class, target_class)}' (percentage points)",
        showgrid=True,
        gridcolor="#EDF1F7",
    )
    fig.update_yaxes(title="", showgrid=False)
    return _apply_base_layout(
        fig,
        title=f"Local Feature Sensitivity — {LABEL_DISPLAY.get(target_class, target_class)}",
        height=310,
    )


def plot_subject_distributions(df: pd.DataFrame, subject_col: str) -> go.Figure:
    """Histogram of a real numeric subject score column from an uploaded dataset."""
    fig = px.histogram(
        df,
        x=subject_col,
        nbins=30,
        color_discrete_sequence=[PALETTE["blue"]],
    )
    fig.update_traces(marker_line_color="#FFFFFF", marker_line_width=0.6)
    fig.update_xaxes(title=subject_col)
    fig.update_yaxes(title="Student Count")
    return _apply_base_layout(fig, title=f"Distribution of {subject_col}", height=300)


def plot_category_distribution(series: pd.Series, title: str) -> go.Figure:
    """Bar chart of categorical counts from real dataset."""
    counts = series.value_counts(dropna=False).reset_index()
    counts.columns = ["Category", "Count"]
    counts["Category"] = counts["Category"].astype(str)
    colors = [LABEL_COLORS.get(c, PALETTE["blue"]) for c in counts["Category"]]
    fig = go.Figure(
        go.Bar(
            x=counts["Category"],
            y=counts["Count"],
            marker_color=colors,
            text=counts["Count"].map(lambda n: f"{n:,}"),
            textposition="outside",
        )
    )
    fig.update_yaxes(title="Students")
    return _apply_base_layout(fig, title=title, height=300)


def plot_correlation_heatmap(corr_df: pd.DataFrame, title: str = "Feature Correlation Matrix (Pearson)") -> go.Figure:
    """Interactive diverging correlation heatmap centered at 0."""
    fig = go.Figure(
        go.Heatmap(
            z=corr_df.to_numpy(),
            x=list(corr_df.columns),
            y=list(corr_df.index),
            zmin=-1.0,
            zmax=1.0,
            zmid=0.0,
            colorscale=[
                [0.0, "#C94A4A"],
                [0.5, "#F7F9FC"],
                [1.0, "#142B4A"],
            ],
            text=corr_df.round(3).astype(str).to_numpy(),
            texttemplate="%{text}",
            textfont=dict(size=9),
            colorbar=dict(title="r"),
        )
    )
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=False, tickangle=-35)
    return _apply_base_layout(fig, title=title, height=440)


def plot_mutual_info_bar(mi_dict: dict[str, float], title: str) -> go.Figure:
    """Horizontal bar chart of actual mutual information scores."""
    items = sorted(mi_dict.items(), key=lambda kv: kv[1])
    labels = [k for k, _ in items]
    values = [float(v) for _, v in items]
    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=PALETTE["blue"],
            text=[f"{v:.5f}" for v in values],
            textposition="outside",
            cliponaxis=False,
        )
    )
    max_val = max(values) if values else 0.01
    fig.update_xaxes(
        range=[0, max(0.01, max_val * 1.35)],
        title="Mutual Information (nats)",
        showgrid=True,
        gridcolor="#EDF1F7",
    )
    fig.update_yaxes(showgrid=False)
    return _apply_base_layout(fig, title=title, height=280)


def plot_cv_accuracy_errorbars(
    cv_df: pd.DataFrame,
    metric_mean_col: str = "accuracy_mean",
    metric_std_col: str = "accuracy_std",
    title: str = "5-Fold CV Accuracy (Mean ± Std)",
) -> go.Figure:
    """Bar chart with actual cross-validation standard deviation error bars."""
    models = cv_df["model"].tolist()
    means = cv_df[metric_mean_col].astype(float).tolist()
    stds = cv_df[metric_std_col].astype(float).tolist()
    colors = [
        PALETTE["muted"] if "Dummy" in m else (PALETTE["blue"] if "Tuned" in m else PALETTE["navy"])
        for m in models
    ]
    fig = go.Figure(
        go.Bar(
            x=models,
            y=means,
            error_y=dict(type="data", array=stds, visible=True, color=PALETTE["text"], thickness=1.4),
            marker_color=colors,
            text=[f"{m:.4f}" for m in means],
            textposition="outside",
        )
    )
    fig.add_hline(
        y=BASELINE_THREE_CLASS,
        line_dash="dash",
        line_color=PALETTE["warning"],
        annotation_text="3-class random baseline (0.3333)",
        annotation_position="top right",
        annotation_font=dict(size=10, color=PALETTE["warning"]),
    )
    fig.update_yaxes(range=[0.25, max(0.40, max(means) + max(stds) + 0.04)], title="Score")
    fig.update_xaxes(tickangle=-25)
    return _apply_base_layout(fig, title=title, height=340)


def plot_confusion_matrix_heatmap(
    matrix: list[list[int]],
    labels: list[str],
    title: str = "Aggregated Out-of-Fold Confusion Matrix",
) -> go.Figure:
    """Clean confusion matrix heatmap using actual out-of-fold predictions."""
    fig = go.Figure(
        go.Heatmap(
            z=matrix,
            x=[f"Pred: {lbl}" for lbl in labels],
            y=[f"True: {lbl}" for lbl in labels],
            colorscale=[
                [0.0, "#F7F9FC"],
                [0.5, "#9FC0E8"],
                [1.0, "#142B4A"],
            ],
            text=[[f"{v:,}" for v in row] for row in matrix],
            texttemplate="%{text}",
            textfont=dict(size=13),
            colorbar=dict(title="Count"),
        )
    )
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=False)
    return _apply_base_layout(fig, title=title, height=320)
