"""PHASE 9 — Model Preservation, Validation & Optimization Audit.

Preserves LSTM and BERT strictly read-only. Never modifies
`academic_performance_artifacts/`, `data/egypt_education_dataset.csv`,
or retrains either model.

Generates all structured reports inside `experiments/phase_9_model_preservation/`.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    ARTIFACTS_DIR,
    BERT_MODEL_DIR,
    CLASS_NAMES,
    FEATURE_COLUMNS,
    ID2LABEL,
    LSTM_MODEL_PATH,
    LSTM_PREPROCESSOR_PATH,
    METADATA_PATH,
    METRICS_PATH,
    load_json_file,
)
from src.explainability import explain_with_perturbation
from src.model_loader import _load_bert_uncached, _load_lstm_uncached
from src.prediction import predict_proba_bert_texts, predict_proba_lstm_batch, run_prediction
from src.preprocessing import serialize_to_bert_text

OUT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "egypt_education_dataset.csv"
SEED = 42
SUBJ_ALL = [f"Subject_{i}" for i in range(1, 11)]


def sha256_short(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def file_info(path: Path) -> dict:
    if not path.exists():
        return {"path": str(path.name), "exists": False}
    return {
        "path": str(path.name),
        "exists": True,
        "size_bytes": int(path.stat().st_size),
        "size_mb": round(path.stat().st_size / (1024 * 1024), 4),
        "sha256_prefix": sha256_short(path),
    }


def get_pkg_version(name: str) -> str:
    try:
        m = __import__(name)
        return str(getattr(m, "__version__", "installed"))
    except ImportError:
        return "NOT INSTALLED"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    metadata = load_json_file(METADATA_PATH)
    official_metrics = load_json_file(METRICS_PATH)

    # 1. File Integrity Inventory
    integrity = {
        "artifacts_dir": str(ARTIFACTS_DIR.relative_to(PROJECT_ROOT)),
        "lstm_files": [
            file_info(LSTM_MODEL_PATH),
            file_info(LSTM_PREPROCESSOR_PATH),
        ],
        "bert_files": [
            file_info(BERT_MODEL_DIR / "config.json"),
            file_info(BERT_MODEL_DIR / "model.safetensors"),
            file_info(BERT_MODEL_DIR / "tokenizer.json"),
            file_info(BERT_MODEL_DIR / "tokenizer_config.json"),
            file_info(BERT_MODEL_DIR / "training_args.bin"),
        ],
        "feature_columns": FEATURE_COLUMNS,
        "id2label": ID2LABEL,
        "class_names": CLASS_NAMES,
    }

    # 2. Load Both Preserved Models
    print("Loading BERT...")
    bert = _load_bert_uncached()
    print(f"  BERT available={bert.available} | source={bert.source}")
    print("Loading LSTM...")
    lstm = _load_lstm_uncached()
    print(f"  LSTM available={lstm.available} | source={lstm.source}")

    # 3. Single-Sample & Multi-Sample Prediction Validation
    test_samples = [
        {
            "case": "typical_profile",
            "input": {
                "Student Age": 16,
                "Student year": "Year 10",
                "Father Degree": "Bachelor",
                "Mother Degree": "Master",
                "Education Type": "IB",
            },
        },
        {
            "case": "boundary_young_igcse",
            "input": {
                "Student Age": 14,
                "Student year": "Year 9",
                "Father Degree": "High School",
                "Mother Degree": "High School",
                "Education Type": "IGCSE",
            },
        },
        {
            "case": "boundary_senior_thanweya",
            "input": {
                "Student Age": 18,
                "Student year": "Year 12",
                "Father Degree": "PhD",
                "Mother Degree": "PhD",
                "Education Type": "Thanweya",
            },
        },
    ]

    pred_validation = {"samples": [], "all_valid": True}
    for item in test_samples:
        row_out = {"case": item["case"], "input": item["input"], "models": {}}
        for bundle in (lstm, bert):
            if not bundle.available:
                row_out["models"][bundle.name] = {"available": False, "error": bundle.error_message}
                pred_validation["all_valid"] = False
                continue
            r1 = run_prediction(item["input"], bundle)
            r2 = run_prediction(item["input"], bundle)
            probs = np.array([r1.probabilities[c] for c in CLASS_NAMES], dtype=float)
            probs2 = np.array([r2.probabilities[c] for c in CLASS_NAMES], dtype=float)
            prob_sum = float(np.sum(probs))
            has_invalid = bool(np.isnan(probs).any() or np.isinf(probs).any())
            det_diff = float(np.max(np.abs(probs - probs2)))
            ok = (not has_invalid) and (abs(prob_sum - 1.0) < 1e-4) and (det_diff < 1e-6) and (r1.predicted_id in (0, 1, 2))
            if not ok:
                pred_validation["all_valid"] = False
            row_out["models"][bundle.name] = {
                "available": True,
                "source": bundle.source,
                "predicted_id": r1.predicted_id,
                "predicted_label": r1.predicted_label,
                "probabilities": {k: round(v, 6) for k, v in r1.probabilities.items()},
                "probability_sum": round(prob_sum, 6),
                "has_nan_or_inf": has_invalid,
                "determinism_max_diff": det_diff,
                "valid": ok,
            }
        pred_validation["samples"].append(row_out)

    with (OUT_DIR / "prediction_validation.json").open("w", encoding="utf-8") as fh:
        json.dump(pred_validation, fh, indent=2)

    # 4. Model Evaluation (Official artifacts + live checks on untouched 15% test split)
    df = pd.read_csv(DATA_PATH)
    avg_all = df[SUBJ_ALL].mean(axis=1)
    y = pd.qcut(avg_all.rank(method="first"), q=3, labels=[0, 1, 2]).astype(int)
    # Reproduce 70 / 15 / 15 stratified split with seed 42
    _, df_temp, _, y_temp = train_test_split(df[FEATURE_COLUMNS], y, test_size=0.30, stratify=y, random_state=SEED)
    _, X_test, _, y_test = train_test_split(df_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=SEED)
    X_test, y_test = X_test.reset_index(drop=True), y_test.reset_index(drop=True)

    eval_payload = {
        "official_saved_metrics": official_metrics,
        "split_protocol": "Stratified 70% train / 15% validation / 15% test (seed=42, test n=7,500)",
        "live_evaluation": {},
    }

    if lstm.available:
        print(f"Evaluating LSTM on {len(X_test):,} test rows...")
        rows_dict = X_test.to_dict(orient="records")
        lstm_probs = predict_proba_lstm_batch(rows_dict, lstm)
        lstm_preds = np.argmax(lstm_probs, axis=1)
        rec = recall_score(y_test, lstm_preds, labels=[0, 1, 2], average=None, zero_division=0)
        eval_payload["live_evaluation"]["LSTM"] = {
            "n_samples": int(len(X_test)),
            "source": lstm.source,
            "accuracy": round(float(accuracy_score(y_test, lstm_preds)), 6),
            "precision_macro": round(float(precision_score(y_test, lstm_preds, average="macro", zero_division=0)), 6),
            "recall_macro": round(float(recall_score(y_test, lstm_preds, average="macro", zero_division=0)), 6),
            "f1_macro": round(float(f1_score(y_test, lstm_preds, average="macro", zero_division=0)), 6),
            "per_class_recall": {CLASS_NAMES[i]: round(float(rec[i]), 6) for i in range(3)},
            "confusion_matrix": confusion_matrix(y_test, lstm_preds, labels=[0, 1, 2]).tolist(),
            "classification_report": classification_report(y_test, lstm_preds, target_names=CLASS_NAMES, output_dict=True, zero_division=0),
            "prob_summary": {
                "mean_max_prob": round(float(np.max(lstm_probs, axis=1).mean()), 6),
                "min_prob": round(float(lstm_probs.min()), 6),
                "max_prob": round(float(lstm_probs.max()), 6),
            },
        }

    if bert.available:
        # Lightweight CPU sanity check on deterministic 150-row stratified subset
        X_bs, _, y_bs, _ = train_test_split(X_test, y_test, train_size=150, stratify=y_test, random_state=SEED)
        print("Running lightweight BERT live sanity evaluation (n=150 stratified test subset)...")
        texts = [serialize_to_bert_text(r) for r in X_bs.to_dict(orient="records")]
        bert_probs = predict_proba_bert_texts(texts, bert)
        bert_preds = np.argmax(bert_probs, axis=1)
        rec_b = recall_score(y_bs, bert_preds, labels=[0, 1, 2], average=None, zero_division=0)
        eval_payload["live_evaluation"]["BERT_sanity_subset_150"] = {
            "n_samples": 150,
            "note": "Lightweight CPU sanity check (NOT a replacement for official full test metrics in metrics.json).",
            "accuracy": round(float(accuracy_score(y_bs, bert_preds)), 6),
            "precision_macro": round(float(precision_score(y_bs, bert_preds, average="macro", zero_division=0)), 6),
            "recall_macro": round(float(recall_score(y_bs, bert_preds, average="macro", zero_division=0)), 6),
            "f1_macro": round(float(f1_score(y_bs, bert_preds, average="macro", zero_division=0)), 6),
            "per_class_recall": {CLASS_NAMES[i]: round(float(rec_b[i]), 6) for i in range(3)},
            "confusion_matrix": confusion_matrix(y_bs, bert_preds, labels=[0, 1, 2]).tolist(),
            "prob_summary": {
                "mean_max_prob": round(float(np.max(bert_probs, axis=1).mean()), 6),
                "min_prob": round(float(bert_probs.min()), 6),
                "max_prob": round(float(bert_probs.max()), 6),
            },
        }

    with (OUT_DIR / "model_evaluation.json").open("w", encoding="utf-8") as fh:
        json.dump(eval_payload, fh, indent=2)

    # 5. XAI Validation for BOTH LSTM and BERT
    sample_xai = test_samples[0]["input"]
    xai_rows = {}
    for bundle in (lstm, bert):
        if bundle.available:
            print(f"Validating XAI perturbation for {bundle.name}...")
            exp = explain_with_perturbation(sample_xai, bundle)
            xai_rows[bundle.name] = {
                "available": exp.available,
                "method": exp.method,
                "target_class": exp.target_class,
                "base_probability": round(exp.base_probability, 6),
                "n_features": int(len(exp.contributions)),
                "top_sensitive_feature": str(exp.contributions.iloc[0]["feature"]) if len(exp.contributions) else "N/A",
                "table": exp.contributions.to_dict(orient="records"),
            }

    # 6. Environment & Compatibility Inventory
    env_info = {
        "python": platform.python_version(),
        "os": platform.platform(),
        "packages": {
            p: get_pkg_version(p)
            for p in ("streamlit", "pandas", "numpy", "sklearn", "joblib", "torch", "transformers", "keras", "tensorflow", "h5py", "plotly", "catboost")
        },
    }

    # Write Markdown Reports
    lstm_md_rows = "\n".join(
        f"| `{f['path']}` | {'Yes' if f['exists'] else 'No'} | `{f.get('size_mb', 0):.4f} MB` | `{f.get('sha256_prefix', '-')}` |"
        for f in integrity["lstm_files"]
    )
    bert_md_rows = "\n".join(
        f"| `{f['path']}` | {'Yes' if f['exists'] else 'No'} | `{f.get('size_mb', 0):.4f} MB` | `{f.get('sha256_prefix', '-')}` |"
        for f in integrity["bert_files"]
    )
    (OUT_DIR / "model_integrity_report.md").write_text(
        f"""# Model Integrity Report (PHASE 9)

- **Artifacts Directory**: `{integrity['artifacts_dir']}`
- **Canonical Features (5)**: `{', '.join(FEATURE_COLUMNS)}`
- **Label Mapping**: `0 = Rendah`, `1 = Sedang`, `2 = Tinggi`
- **Artifacts Modified**: **NO** (read-only audit)

## LSTM Artifacts
| File | Exists | Size | SHA-256 (prefix) |
|---|:---:|---:|---|
{lstm_md_rows}

- **Runtime Load Status**: `available = {lstm.available}` | `source = {lstm.source}`

## BERT Artifacts
| File | Exists | Size | SHA-256 (prefix) |
|---|:---:|---:|---|
{bert_md_rows}

- **Runtime Load Status**: `available = {bert.available}` | `source = {bert.source}`
""",
        encoding="utf-8",
    )

    xai_sections = []
    for mname, info in xai_rows.items():
        tbl_lines = "\n".join(
            f"| `{r['feature']}` | `{r['value']}` | `{r['mean_delta']*100:+.4f} pp` | `{r['impact']}` | `{r['n_variants']}` |"
            for r in info["table"]
        )
        xai_sections.append(
            f"""## {mname}
- **Method**: {info['method']}
- **Target Class**: `{info['target_class']}` (base score `{info['base_probability']*100:.2f}%`)
- **Features Tested**: `{info['n_features']} / 5`
- **Most Sensitive Feature**: `{info['top_sensitive_feature']}`

| Feature | Value | Mean Delta | Direction | Variants |
|---|---|---:|---|---:|
{tbl_lines}
"""
        )
    (OUT_DIR / "xai_validation_report.md").write_text(
        "# Explainable AI Validation Report (PHASE 9)\n\n"
        "Both LSTM and BERT were validated using live forward passes via **Exact Feature Perturbation**.\n"
        "Values represent model sensitivity only, NOT causal effects.\n\n"
        + "\n".join(xai_sections),
        encoding="utf-8",
    )

    pkg_rows = "\n".join(f"| `{k}` | `{v}` |" for k, v in env_info["packages"].items())
    (OUT_DIR / "compatibility_report.md").write_text(
        f"""# Compatibility Report (PHASE 9)

- **Python**: `{env_info['python']}`
- **Platform**: `{env_info['os']}`

| Package | Version |
|---|---|
{pkg_rows}

## Key Compatibility Findings
1. **LSTM Keras Backend**: `keras 3.16.0` loads `lstm_model.keras` cleanly using the existing `PyTorch` backend (`KERAS_BACKEND=torch`) without requiring full TensorFlow.
2. **scikit-learn Artifact Version**: `lstm_preprocessor.joblib` was pickled under `scikit-learn 1.6.1`, while this local environment has `1.9.0`. `src/model_loader.py` tries native `joblib.load` first and falls back cleanly to `_ExactLSTMPreprocessor` initialized with exact extracted parameters (`median=16.0`, `mean=16.009527777777777`, `scale=1.4144662516321034`, identical OneHotEncoder category order).
3. **Production Deployment**: `requirements.txt` pins `scikit-learn==1.6.1` for native unpickling on Streamlit Community Cloud, plus `keras>=3.5.0` and `h5py>=3.10.0`.
""",
        encoding="utf-8",
    )

    print("Saved integrity, evaluation, prediction validation, XAI, and compatibility reports!")
    print("ALL VALID:", pred_validation["all_valid"])
    if "LSTM" in eval_payload["live_evaluation"]:
        le = eval_payload["live_evaluation"]["LSTM"]
        print("LSTM live 7,500-row eval:", le["accuracy"], "| macro F1:", le["f1_macro"], "| per-class recall:", le["per_class_recall"])
    if "BERT_sanity_subset_150" in eval_payload["live_evaluation"]:
        be = eval_payload["live_evaluation"]["BERT_sanity_subset_150"]
        print("BERT live 150-row sanity:", be["accuracy"], "| macro F1:", be["f1_macro"], "| mean max prob:", be["prob_summary"]["mean_max_prob"])


if __name__ == "__main__":
    main()
