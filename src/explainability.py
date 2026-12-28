"""Explainable AI helpers strictly compatible with the loaded models.

No fabricated SHAP or importance values are ever generated. Every contribution
score is computed directly from real model forward passes via either:
1. LIME (when `lime` is installed), or
2. Exact single-feature perturbation / occlusion sensitivity across the model's
   5 actual input features.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.config import CATEGORY_OPTIONS, CLASS_NAMES, FEATURE_COLUMNS, ID2LABEL
from src.model_loader import ModelBundle
from src.prediction import predict_proba_bert_texts, predict_proba_lstm_batch
from src.preprocessing import serialize_to_bert_text, validate_student_input


@dataclass
class ExplanationResult:
    """Standardized local explanation for a single student prediction."""

    method: str
    model_name: str
    target_class: str
    target_class_id: int
    base_probability: float
    contributions: pd.DataFrame  # columns: feature, value, mean_delta, min_delta, max_delta, impact
    notes: str
    available: bool = True


def _predict_batch(rows: list[dict[str, Any]], bundle: ModelBundle) -> np.ndarray:
    """Run real batch inference for a list of validated student feature dicts."""
    if bundle.name == "BERT":
        texts = [serialize_to_bert_text(r) for r in rows]
        return predict_proba_bert_texts(texts, bundle)
    if bundle.name == "LSTM":
        return predict_proba_lstm_batch(rows, bundle)
    raise ValueError(f"Unsupported model for explanation: {bundle.name}")


def _alternative_values(feature: str, current_value: Any) -> list[Any]:
    """Generate realistic reference values for perturbation sensitivity."""
    if feature == "Student Age":
        candidates = [14, 15, 16, 17, 18, 19]
        return [v for v in candidates if v != current_value]
    options = CATEGORY_OPTIONS.get(feature, [])
    return [v for v in options if v != current_value]


def explain_with_perturbation(
    raw_input: dict[str, Any],
    bundle: ModelBundle,
    target_class_id: int | None = None,
) -> ExplanationResult:
    """Compute exact leave-one-feature-out sensitivity via real model inference.

    For each of the 5 features, we substitute every other valid category (or
    representative age values) while holding the other 4 features fixed, and
    measure:
        delta = P(target_class | original) - P(target_class | perturbed)

    Positive delta means the student's actual feature value *increases* the
    predicted score for `target_class` relative to the alternatives.
    """
    is_valid, errors, cleaned = validate_student_input(raw_input)
    if not is_valid:
        raise ValueError(" ".join(errors))
    if not bundle.available:
        return ExplanationResult(
            method="Perturbation Sensitivity",
            model_name=bundle.name,
            target_class="",
            target_class_id=-1,
            base_probability=0.0,
            contributions=pd.DataFrame(),
            notes=bundle.error_message or f"{bundle.name} model is unavailable.",
            available=False,
        )

    batch_rows: list[dict[str, Any]] = [dict(cleaned)]
    slice_map: list[tuple[str, int, int]] = []
    cursor = 1

    for feat in FEATURE_COLUMNS:
        alts = _alternative_values(feat, cleaned[feat])
        for alt in alts:
            mod = dict(cleaned)
            mod[feat] = alt
            batch_rows.append(mod)
        slice_map.append((feat, cursor, cursor + len(alts)))
        cursor += len(alts)

    probs = _predict_batch(batch_rows, bundle)
    base_probs = probs[0]

    if target_class_id is None:
        target_class_id = int(np.argmax(base_probs))
    target_label = ID2LABEL[target_class_id]
    base_p = float(base_probs[target_class_id])

    records: list[dict[str, Any]] = []
    for feat, start, end in slice_map:
        alt_ps = probs[start:end, target_class_id]
        deltas = base_p - alt_ps  # positive => original value pushes score UP
        mean_delta = float(np.mean(deltas)) if len(deltas) else 0.0
        records.append(
            {
                "feature": feat,
                "value": str(cleaned[feat]),
                "mean_delta": mean_delta,
                "min_delta": float(np.min(deltas)) if len(deltas) else 0.0,
                "max_delta": float(np.max(deltas)) if len(deltas) else 0.0,
                "impact": (
                    "Increases score"
                    if mean_delta > 1e-6
                    else ("Decreases score" if mean_delta < -1e-6 else "Minimal / Neutral")
                ),
                "n_variants": int(end - start),
            }
        )

    contrib_df = (
        pd.DataFrame(records)
        .sort_values("mean_delta", key=lambda s: s.abs(), ascending=False)
        .reset_index(drop=True)
    )

    return ExplanationResult(
        method="Exact Feature Perturbation (Counterfactual Sensitivity)",
        model_name=bundle.name,
        target_class=target_label,
        target_class_id=target_class_id,
        base_probability=base_p,
        contributions=contrib_df,
        notes=(
            "Computed directly from live model forward passes by replacing each feature "
            "with its other valid values while holding all remaining features constant. "
            "Reflects model sensitivity only — not causal impact on student outcomes."
        ),
        available=True,
    )


def explain_bert_with_lime(
    raw_input: dict[str, Any],
    bundle: ModelBundle,
    target_class_id: int | None = None,
    num_samples: int = 120,
) -> ExplanationResult:
    """Run LIME TextExplainer on the serialized BERT input when `lime` is installed."""
    if not bundle.available or bundle.name != "BERT":
        return ExplanationResult(
            method="LIME TextExplainer",
            model_name=bundle.name,
            target_class="",
            target_class_id=-1,
            base_probability=0.0,
            contributions=pd.DataFrame(),
            notes="LIME TextExplainer requires an available BERT model.",
            available=False,
        )

    try:
        from lime.lime_text import LimeTextExplainer  # type: ignore
    except ImportError:
        return ExplanationResult(
            method="LIME TextExplainer",
            model_name="BERT",
            target_class="",
            target_class_id=-1,
            base_probability=0.0,
            contributions=pd.DataFrame(),
            notes="Optional package `lime` is not installed. Install `lime>=0.2.0.1` to enable LIME.",
            available=False,
        )

    is_valid, errors, cleaned = validate_student_input(raw_input)
    if not is_valid:
        raise ValueError(" ".join(errors))

    text = serialize_to_bert_text(cleaned)
    base_probs = predict_proba_bert_texts([text], bundle)[0]
    if target_class_id is None:
        target_class_id = int(np.argmax(base_probs))
    target_label = ID2LABEL[target_class_id]

    explainer = LimeTextExplainer(class_names=CLASS_NAMES, split_expression=r"\s*;\s*")
    exp = explainer.explain_instance(
        text,
        lambda samples: predict_proba_bert_texts(samples, bundle),
        labels=[target_class_id],
        num_features=len(FEATURE_COLUMNS),
        num_samples=num_samples,
    )

    records = []
    for segment, weight in exp.as_list(label=target_class_id):
        feat_name = segment.split(":", 1)[0].strip() if ":" in segment else segment
        feat_val = segment.split(":", 1)[1].strip() if ":" in segment else ""
        records.append(
            {
                "feature": feat_name,
                "value": feat_val,
                "mean_delta": float(weight),
                "min_delta": float(weight),
                "max_delta": float(weight),
                "impact": (
                    "Increases score"
                    if weight > 0
                    else ("Decreases score" if weight < 0 else "Minimal / Neutral")
                ),
                "n_variants": num_samples,
            }
        )

    return ExplanationResult(
        method="LIME TextExplainer (Segment-Level)",
        model_name="BERT",
        target_class=target_label,
        target_class_id=target_class_id,
        base_probability=float(base_probs[target_class_id]),
        contributions=pd.DataFrame(records),
        notes=(
            f"Estimated using LIME ({num_samples} perturbed text samples split on `;`). "
            "Weights reflect local linear surrogate approximation of model behavior, not causality."
        ),
        available=True,
    )


def is_lime_installed() -> bool:
    """Return True if optional `lime` package is importable."""
    try:
        import lime  # noqa: F401

        return True
    except ImportError:
        return False
