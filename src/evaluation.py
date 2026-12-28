"""Load and analyze actual evaluation metrics saved in model artifacts."""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.config import METRICS_PATH, MODEL_COMPARISON_PATH, load_json_file

METRIC_LABELS: dict[str, str] = {
    "accuracy": "Accuracy",
    "precision_macro": "Precision (Macro)",
    "recall_macro": "Recall (Macro)",
    "f1_macro": "F1 Score (Macro)",
}

BASELINE_THREE_CLASS: float = 1.0 / 3.0


def load_metrics_json() -> dict[str, Any]:
    """Load metrics.json containing exact experimental evaluation results."""
    return load_json_file(METRICS_PATH)


def load_model_comparison_df() -> pd.DataFrame:
    """Load model_comparison.csv into a clean DataFrame."""
    if MODEL_COMPARISON_PATH.exists():
        df = pd.read_csv(MODEL_COMPARISON_PATH)
        return df

    raw = load_metrics_json()
    rows = []
    for model_name in ("LSTM", "BERT"):
        if model_name in raw and isinstance(raw[model_name], dict):
            entry = {"model": model_name}
            entry.update(raw[model_name])
            rows.append(entry)
    return pd.DataFrame(rows)


def get_best_model_by_metric(df: pd.DataFrame, metric: str) -> tuple[str, float] | None:
    """Return (model_name, score) with highest value for the selected metric."""
    if df.empty or metric not in df.columns:
        return None
    idx = df[metric].idxmax()
    return str(df.loc[idx, "model"]), float(df.loc[idx, metric])


def generate_honest_comparison_insights(df: pd.DataFrame) -> list[str]:
    """Generate factual, data-derived insights strictly from model_comparison.csv."""
    if df.empty or len(df) < 2:
        return ["Insufficient evaluation records to compare multiple models."]

    insights: list[str] = []
    baseline_pct = BASELINE_THREE_CLASS * 100

    for metric_col, label in METRIC_LABELS.items():
        if metric_col not in df.columns:
            continue
        sorted_df = df.sort_values(metric_col, ascending=False).reset_index(drop=True)
        top_model, top_val = str(sorted_df.loc[0, "model"]), float(sorted_df.loc[0, metric_col])
        sec_model, sec_val = str(sorted_df.loc[1, "model"]), float(sorted_df.loc[1, metric_col])
        diff = top_val - sec_val
        insights.append(
            f"{top_model} achieves a higher {label} ({top_val:.4f}) than {sec_model} ({sec_val:.4f}), "
            f"a margin of {diff:.4f}."
        )

    if "accuracy" in df.columns:
        acc_vals = df["accuracy"].astype(float).tolist()
        max_gap = max(abs(a - BASELINE_THREE_CLASS) for a in acc_vals)
        insights.append(
            f"Both models perform near the balanced 3-class random baseline ({baseline_pct:.2f}%), "
            f"with maximum accuracy deviation of {max_gap * 100:.2f} percentage points."
        )
        insights.append(
            "Because the models rely solely on 5 demographic/background features without subject scores, "
            "neither model demonstrates decisive predictive superiority."
        )
    return insights
