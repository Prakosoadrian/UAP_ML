"""PHASE 10 — Advanced LSTM & BERT Optimization Using Academic Subject Features.

Rules enforced:
- Preserves LSTM and BERT as primary models (real training/fine-tuning).
- NEVER modifies `data/egypt_education_dataset.csv`, `academic_performance_artifacts/`,
  or production Streamlit app files.
- Saves ALL outputs & optimized checkpoints strictly inside `experiments/phase_10_optimization/`.
- Uses 80% dev / 20% untouched test split (seed=42), train-derived quantile thresholds
  computed ONLY from the training fold / dev set, and fit-inside-fold preprocessing.
- Scenario C (Full Academic, Subject_1..10 -> target_all) is explicitly labeled as
  `target-derived classification` (mathematical target overlap) and strictly separated
  from Scenarios A and B.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import warnings
from pathlib import Path
from typing import Any

# Configure Keras 3 PyTorch backend safely before importing keras
os.environ.setdefault("KERAS_BACKEND", "torch")
if not os.environ.get("KERAS_HOME"):
    os.environ["KERAS_HOME"] = str(Path(tempfile.gettempdir()) / "edupredict_keras")

import joblib
import keras
import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from transformers import AutoModelForSequenceClassification, AutoTokenizer

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import BERT_MODEL_DIR, CLASS_NAMES, METRICS_PATH, load_json_file

OUT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "egypt_education_dataset.csv"
SEED = 42

SUBJ_ALL = [f"Subject_{i}" for i in range(1, 11)]
SUBJ_1_5 = [f"Subject_{i}" for i in range(1, 6)]
SUBJ_6_10 = [f"Subject_{i}" for i in range(6, 11)]
DEMO_NUM = ["Student Age"]
DEMO_CAT = ["Student year", "Father Degree", "Mother Degree", "Education Type"]
DEMO_COLS = DEMO_NUM + DEMO_CAT
LABEL_NAMES = list(CLASS_NAMES)  # ["Rendah", "Sedang", "Tinggi"]


def set_all_seeds(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    keras.utils.set_random_seed(seed)


def compute_train_thresholds(avg_scores: np.ndarray) -> tuple[float, float]:
    """Compute tertile quantile thresholds strictly on training/dev scores."""
    q33, q67 = np.quantile(avg_scores, [1.0 / 3.0, 2.0 / 3.0])
    return float(q33), float(q67)


def apply_thresholds(avg_scores: np.ndarray, q33: float, q67: float) -> np.ndarray:
    """Map continuous average scores to {0: Rendah, 1: Sedang, 2: Tinggi}."""
    labels = np.zeros(len(avg_scores), dtype=np.int64)
    labels[avg_scores > q33] = 1
    labels[avg_scores > q67] = 2
    return labels


def multiclass_brier_score(y_true: np.ndarray, probs: np.ndarray) -> float:
    one_hot = np.eye(3, dtype=np.float64)[y_true]
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    confidences = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    accuracies = (preds == y_true).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        mask = (confidences > bins[i]) & (confidences <= bins[i + 1])
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(accuracies[mask].mean()) - float(confidences[mask].mean()))
    return float(ece)


def compute_full_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, Any]:
    probs = np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1.0)
    probs = probs / probs.sum(axis=1, keepdims=True)
    preds = np.argmax(probs, axis=1)

    rec = recall_score(y_true, preds, labels=[0, 1, 2], average=None, zero_division=0)
    prec = precision_score(y_true, preds, labels=[0, 1, 2], average=None, zero_division=0)
    f1c = f1_score(y_true, preds, labels=[0, 1, 2], average=None, zero_division=0)

    try:
        roc_auc = float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro", labels=[0, 1, 2]))
    except ValueError:
        roc_auc = float("nan")

    return {
        "n_samples": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, preds)), 6),
        "precision_macro": round(float(precision_score(y_true, preds, average="macro", zero_division=0)), 6),
        "recall_macro": round(float(recall_score(y_true, preds, average="macro", zero_division=0)), 6),
        "f1_macro": round(float(f1_score(y_true, preds, average="macro", zero_division=0)), 6),
        "per_class_precision": {LABEL_NAMES[i]: round(float(prec[i]), 6) for i in range(3)},
        "per_class_recall": {LABEL_NAMES[i]: round(float(rec[i]), 6) for i in range(3)},
        "per_class_f1": {LABEL_NAMES[i]: round(float(f1c[i]), 6) for i in range(3)},
        "roc_auc_ovr_macro": None if np.isnan(roc_auc) else round(roc_auc, 6),
        "log_loss": round(float(log_loss(y_true, probs, labels=[0, 1, 2])), 6),
        "brier_score": round(multiclass_brier_score(y_true, probs), 6),
        "mean_max_prob": round(float(np.max(probs, axis=1).mean()), 6),
        "ece_10bin": round(expected_calibration_error(y_true, probs), 6),
        "confusion_matrix": confusion_matrix(y_true, preds, labels=[0, 1, 2]).tolist(),
        "classification_report": classification_report(
            y_true, preds, labels=[0, 1, 2], target_names=LABEL_NAMES, output_dict=True, zero_division=0
        ),
    }


def make_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                num_cols,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                cat_cols,
            ),
        ]
    )


def build_lstm_model(n_features: int, units: int, dropout: float, lr: float) -> keras.Model:
    model = keras.Sequential(
        [
            keras.layers.Input(shape=(n_features, 1)),
            keras.layers.LSTM(units, activation="tanh"),
            keras.layers.Dropout(dropout),
            keras.layers.Dense(32, activation="relu"),
            keras.layers.Dropout(dropout),
            keras.layers.Dense(3, activation="softmax"),
        ],
        name="phase10_optimized_lstm",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def serialize_row_text(row: dict[str, Any], feature_cols: list[str]) -> str:
    """Serialize tabular row identically for BERT training and inference."""
    parts = []
    for col in feature_cols:
        val = row[col]
        if pd.isna(val):
            val_str = "Unknown"
        elif isinstance(val, (float, np.floating)):
            val_str = f"{float(val):.1f}" if col.startswith("Subject_") else str(int(val)) if float(val).is_integer() else f"{float(val):.1f}"
        else:
            val_str = str(val)
        label_col = col.replace("_", " ") if col.startswith("Subject_") else col
        parts.append(f"{label_col}: {val_str}")
    return " ; ".join(parts)


def run_lstm_scenario(
    scenario_key: str,
    df_dev: pd.DataFrame,
    df_test: pd.DataFrame,
    num_cols: list[str],
    cat_cols: list[str],
    target_avg_col: str,
    save_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run controlled LSTM optimization (3 candidates) with train-derived thresholds."""
    set_all_seeds(SEED)
    feature_cols = num_cols + cat_cols
    configs = [
        {"name": "lstm_c1_u32_d02_lr1e3", "units": 32, "dropout": 0.2, "lr": 1e-3, "batch_size": 64, "cw": False},
        {"name": "lstm_c2_u64_d03_lr1e3_cw", "units": 64, "dropout": 0.3, "lr": 1e-3, "batch_size": 64, "cw": True},
        {"name": "lstm_c3_u32_d03_lr1e4", "units": 32, "dropout": 0.3, "lr": 1e-4, "batch_size": 32, "cw": False},
    ]

    # Use stratified 20,000-row dev subset for fast 3-fold CV hyperparameter selection,
    # then refit winning LSTM on FULL 40,000-row dev set and evaluate on untouched 10,000-row test set.
    q33_dev, q67_dev = compute_train_thresholds(df_dev[target_avg_col].to_numpy())
    y_dev_all = apply_thresholds(df_dev[target_avg_col].to_numpy(), q33_dev, q67_dev)
    y_test = apply_thresholds(df_test[target_avg_col].to_numpy(), q33_dev, q67_dev)

    idx_cv, _ = train_test_split(np.arange(len(df_dev)), train_size=15000, stratify=y_dev_all, random_state=SEED)
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)

    best_cfg = configs[0]
    best_cv_f1 = -1.0
    cv_records = []

    print(f"  [LSTM | {scenario_key}] Running 3-config x 3-fold CV selection (n=15,000 dev subset)...")
    for cfg in configs:
        fold_f1s, fold_accs = [], []
        for tr_i, va_i in skf.split(idx_cv, y_dev_all[idx_cv]):
            tr_idx = idx_cv[tr_i]
            va_idx = idx_cv[va_i]
            q33_f, q67_f = compute_train_thresholds(df_dev.iloc[tr_idx][target_avg_col].to_numpy())
            y_tr = apply_thresholds(df_dev.iloc[tr_idx][target_avg_col].to_numpy(), q33_f, q67_f)
            y_va = apply_thresholds(df_dev.iloc[va_idx][target_avg_col].to_numpy(), q33_f, q67_f)

            pre = make_preprocessor(num_cols, cat_cols)
            X_tr = pre.fit_transform(df_dev.iloc[tr_idx][feature_cols]).astype(np.float32)
            X_va = pre.transform(df_dev.iloc[va_idx][feature_cols]).astype(np.float32)
            X_tr = X_tr.reshape((X_tr.shape[0], X_tr.shape[1], 1))
            X_va = X_va.reshape((X_va.shape[0], X_va.shape[1], 1))

            cw_dict = None
            if cfg["cw"]:
                w = compute_class_weight("balanced", classes=np.array([0, 1, 2]), y=y_tr)
                cw_dict = {i: float(w[i]) for i in range(3)}

            set_all_seeds(SEED)
            mdl = build_lstm_model(X_tr.shape[1], cfg["units"], cfg["dropout"], cfg["lr"])
            es = keras.callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)
            mdl.fit(
                X_tr, y_tr,
                validation_data=(X_va, y_va),
                epochs=6,
                batch_size=cfg["batch_size"],
                class_weight=cw_dict,
                callbacks=[es],
                verbose=0,
            )
            va_probs = mdl.predict(X_va, verbose=0)
            va_preds = np.argmax(va_probs, axis=1)
            fold_accs.append(float(accuracy_score(y_va, va_preds)))
            fold_f1s.append(float(f1_score(y_va, va_preds, average="macro", zero_division=0)))

        mean_f1 = float(np.mean(fold_f1s))
        cv_records.append(
            {
                "config": cfg["name"],
                "params": cfg,
                "cv_accuracy_mean": round(float(np.mean(fold_accs)), 6),
                "cv_accuracy_std": round(float(np.std(fold_accs)), 6),
                "cv_f1_macro_mean": round(mean_f1, 6),
                "cv_f1_macro_std": round(float(np.std(fold_f1s)), 6),
            }
        )
        if mean_f1 > best_cv_f1:
            best_cv_f1 = mean_f1
            best_cfg = cfg
        print(f"    - {cfg['name']}: CV acc={np.mean(fold_accs):.4f}, CV macro F1={mean_f1:.4f}")

    # Final fit on full 40,000 dev set (90% train / 10% early-stopping val), evaluate on 10,000 untouched test
    print(f"  [LSTM | {scenario_key}] Refitting winner '{best_cfg['name']}' on full 40,000 dev set...")
    tr_f, es_f = train_test_split(np.arange(len(df_dev)), test_size=0.10, stratify=y_dev_all, random_state=SEED)
    pre_final = make_preprocessor(num_cols, cat_cols)
    X_tr_f = pre_final.fit_transform(df_dev.iloc[tr_f][feature_cols]).astype(np.float32)
    X_es_f = pre_final.transform(df_dev.iloc[es_f][feature_cols]).astype(np.float32)
    X_te_f = pre_final.transform(df_test[feature_cols]).astype(np.float32)

    X_tr_f = X_tr_f.reshape((X_tr_f.shape[0], X_tr_f.shape[1], 1))
    X_es_f = X_es_f.reshape((X_es_f.shape[0], X_es_f.shape[1], 1))
    X_te_f = X_te_f.reshape((X_te_f.shape[0], X_te_f.shape[1], 1))

    y_tr_f = y_dev_all[tr_f]
    y_es_f = y_dev_all[es_f]
    cw_final = None
    if best_cfg["cw"]:
        w = compute_class_weight("balanced", classes=np.array([0, 1, 2]), y=y_tr_f)
        cw_final = {i: float(w[i]) for i in range(3)}

    set_all_seeds(SEED)
    final_model = build_lstm_model(X_tr_f.shape[1], best_cfg["units"], best_cfg["dropout"], best_cfg["lr"])
    es_cb = keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
    t0 = time.time()
    hist = final_model.fit(
        X_tr_f, y_tr_f,
        validation_data=(X_es_f, y_es_f),
        epochs=10,
        batch_size=best_cfg["batch_size"],
        class_weight=cw_final,
        callbacks=[es_cb],
        verbose=0,
    )
    train_sec = round(time.time() - t0, 2)

    test_probs = final_model.predict(X_te_f, verbose=0)
    test_metrics = compute_full_metrics(y_test, test_probs)

    # Save optimized LSTM artifact separately
    save_dir.mkdir(parents=True, exist_ok=True)
    final_model.save(save_dir / f"{scenario_key}_lstm.keras")
    joblib.dump(pre_final, save_dir / f"{scenario_key}_preprocessor.joblib")
    with (save_dir / f"{scenario_key}_thresholds.json").open("w", encoding="utf-8") as fh:
        json.dump({"q33": q33_dev, "q67": q67_dev, "feature_columns": feature_cols}, fh, indent=2)

    print(
        f"    -> Untouched test (n={len(y_test)}): Acc={test_metrics['accuracy']:.4f}, "
        f"Macro F1={test_metrics['f1_macro']:.4f}, LogLoss={test_metrics['log_loss']:.4f}, "
        f"Brier={test_metrics['brier_score']:.4f} ({train_sec}s)"
    )

    summary = {
        "best_config": best_cfg["name"],
        "best_params": best_cfg,
        "epochs_run": int(len(hist.history["loss"])),
        "train_seconds_final": train_sec,
        "cv_trials": cv_records,
        "thresholds_train_derived": {"q33": q33_dev, "q67": q67_dev},
        "test_metrics": test_metrics,
    }
    return summary, {"test_probs_mean_max": test_metrics["mean_max_prob"]}


def run_bert_scenario(
    scenario_key: str,
    df_dev: pd.DataFrame,
    df_test: pd.DataFrame,
    feature_cols: list[str],
    target_avg_col: str,
    save_dir: Path,
) -> dict[str, Any]:
    """Compute-bounded real BERT fine-tuning starting from saved checkpoint (CPU-friendly)."""
    set_all_seeds(SEED)
    q33_dev, q67_dev = compute_train_thresholds(df_dev[target_avg_col].to_numpy())
    y_dev_all = apply_thresholds(df_dev[target_avg_col].to_numpy(), q33_dev, q67_dev)
    y_test_all = apply_thresholds(df_test[target_avg_col].to_numpy(), q33_dev, q67_dev)

    # Explicit CPU compute budget (documented transparently in final report)
    idx_tr, idx_va = train_test_split(
        np.arange(len(df_dev)), train_size=320, test_size=120, stratify=y_dev_all, random_state=SEED
    )
    idx_te, _ = train_test_split(
        np.arange(len(df_test)), train_size=240, stratify=y_test_all, random_state=SEED
    )

    tok = AutoTokenizer.from_pretrained(str(BERT_MODEL_DIR))
    tr_texts = [serialize_row_text(r, feature_cols) for r in df_dev.iloc[idx_tr][feature_cols].to_dict(orient="records")]
    va_texts = [serialize_row_text(r, feature_cols) for r in df_dev.iloc[idx_va][feature_cols].to_dict(orient="records")]
    te_texts = [serialize_row_text(r, feature_cols) for r in df_test.iloc[idx_te][feature_cols].to_dict(orient="records")]

    enc_tr = tok(tr_texts, padding=True, truncation=True, max_length=128, return_tensors="pt")
    enc_va = tok(va_texts, padding=True, truncation=True, max_length=128, return_tensors="pt")
    enc_te = tok(te_texts, padding=True, truncation=True, max_length=128, return_tensors="pt")
    y_tr_t = torch.tensor(y_dev_all[idx_tr], dtype=torch.long)
    y_va_np = y_dev_all[idx_va]
    y_te_np = y_test_all[idx_te]

    configs = [
        {"name": "bert_c1_lr2e5_bs16_ep2", "lr": 2e-5, "batch_size": 16, "epochs": 2},
        {"name": "bert_c2_lr1e5_bs16_ep2", "lr": 1e-5, "batch_size": 16, "epochs": 2},
    ]

    best_f1 = -1.0
    best_cfg = configs[0]
    best_state = None
    trials = []

    print(f"  [BERT | {scenario_key}] Fine-tuning from saved checkpoint (CPU budget: 320 tr / 120 val / 240 test)...")
    for cfg in configs:
        set_all_seeds(SEED)
        mdl = AutoModelForSequenceClassification.from_pretrained(str(BERT_MODEL_DIR))
        opt = torch.optim.AdamW(mdl.parameters(), lr=cfg["lr"], weight_decay=0.01)
        bs = cfg["batch_size"]
        t0 = time.time()
        mdl.train()
        for _ in range(cfg["epochs"]):
            perm = torch.randperm(len(y_tr_t))
            for start in range(0, len(y_tr_t), bs):
                bidx = perm[start : start + bs]
                opt.zero_grad()
                out = mdl(
                    input_ids=enc_tr["input_ids"][bidx],
                    attention_mask=enc_tr["attention_mask"][bidx],
                    labels=y_tr_t[bidx],
                )
                out.loss.backward()
                opt.step()

        mdl.eval()
        va_probs_list = []
        with torch.no_grad():
            for start in range(0, len(y_va_np), 32):
                logits = mdl(
                    input_ids=enc_va["input_ids"][start : start + 32],
                    attention_mask=enc_va["attention_mask"][start : start + 32],
                ).logits
                va_probs_list.append(torch.softmax(logits, dim=-1).cpu().numpy())
        va_probs = np.concatenate(va_probs_list, axis=0)
        va_f1 = float(f1_score(y_va_np, np.argmax(va_probs, axis=1), average="macro", zero_division=0))
        va_acc = float(accuracy_score(y_va_np, np.argmax(va_probs, axis=1)))
        elapsed = round(time.time() - t0, 2)
        trials.append(
            {
                "config": cfg["name"],
                "params": cfg,
                "val_accuracy": round(va_acc, 6),
                "val_f1_macro": round(va_f1, 6),
                "train_seconds": elapsed,
            }
        )
        print(f"    - {cfg['name']}: val acc={va_acc:.4f}, val macro F1={va_f1:.4f} ({elapsed}s)")
        if va_f1 > best_f1:
            best_f1 = va_f1
            best_cfg = cfg
            best_state = {k: v.cpu().clone() for k, v in mdl.state_dict().items()}

    # Evaluate winning fine-tuned BERT on untouched 240-row stratified test subset
    best_model = AutoModelForSequenceClassification.from_pretrained(str(BERT_MODEL_DIR))
    best_model.load_state_dict(best_state)
    best_model.eval()
    te_probs_list = []
    with torch.no_grad():
        for start in range(0, len(y_te_np), 32):
            logits = best_model(
                input_ids=enc_te["input_ids"][start : start + 32],
                attention_mask=enc_te["attention_mask"][start : start + 32],
            ).logits
            te_probs_list.append(torch.softmax(logits, dim=-1).cpu().numpy())
    te_probs = np.concatenate(te_probs_list, axis=0)
    te_metrics = compute_full_metrics(y_te_np, te_probs)

    # Save best Scenario B checkpoint only (keep disk usage reasonable)
    saved_path = ""
    if scenario_key == "scenario_B_early_academic":
        save_dir.mkdir(parents=True, exist_ok=True)
        best_model.save_pretrained(save_dir)
        tok.save_pretrained(save_dir)
        saved_path = str(save_dir.relative_to(PROJECT_ROOT))

    print(
        f"    -> Test subset (n={len(y_te_np)}): Acc={te_metrics['accuracy']:.4f}, "
        f"Macro F1={te_metrics['f1_macro']:.4f}, LogLoss={te_metrics['log_loss']:.4f}"
    )

    return {
        "best_config": best_cfg["name"],
        "best_params": best_cfg,
        "cpu_budget_note": "Fine-tuned on 320 stratified train rows, validated on 120, evaluated on 240 untouched test rows (CPU-only machine, no CUDA).",
        "saved_checkpoint": saved_path,
        "trials": trials,
        "thresholds_train_derived": {"q33": q33_dev, "q67": q67_dev},
        "test_metrics": te_metrics,
    }


def save_scenario_outputs(sc_dir: Path, payload: dict[str, Any], rows: list[dict[str, Any]], cms: dict[str, Any]) -> None:
    sc_dir.mkdir(parents=True, exist_ok=True)
    with (sc_dir / "metrics.json").open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    with (sc_dir / "confusion_matrices.json").open("w", encoding="utf-8") as fh:
        json.dump({"labels": LABEL_NAMES, "matrices": cms}, fh, indent=2)
    pd.DataFrame(rows).to_csv(sc_dir / "results.csv", index=False)


def main() -> None:
    print("=== PHASE 10: Advanced LSTM & BERT Optimization ===")
    df = pd.read_csv(DATA_PATH)
    df["avg_all"] = df[SUBJ_ALL].mean(axis=1)
    df["avg_6_10"] = df[SUBJ_6_10].mean(axis=1)

    # Global stratified 80% dev / 20% untouched test split based on avg_all tertiles
    y_split = pd.qcut(df["avg_all"].rank(method="first"), q=3, labels=[0, 1, 2]).astype(int)
    df_dev, df_test = train_test_split(df, test_size=0.20, stratify=y_split, random_state=SEED)
    df_dev, df_test = df_dev.reset_index(drop=True), df_test.reset_index(drop=True)

    official_metrics = load_json_file(METRICS_PATH)

    scenarios = [
        (
            "scenario_A_demographic",
            "Scenario A — Demographic-Only (5 Demo -> target_all)",
            "valid_prediction",
            DEMO_NUM,
            DEMO_CAT,
            "avg_all",
        ),
        (
            "scenario_B_early_academic",
            "Scenario B — Early Academic (5 Demo + Subject_1..5 -> target_6_10, NO overlap)",
            "valid_prediction",
            DEMO_NUM + SUBJ_1_5,
            DEMO_CAT,
            "avg_6_10",
        ),
        (
            "scenario_C_full_academic",
            "Scenario C — Full Academic (5 Demo + Subject_1..10 -> target_all, TARGET-DERIVED CLASSIFICATION)",
            "target-derived classification",
            DEMO_NUM + SUBJ_ALL,
            DEMO_CAT,
            "avg_all",
        ),
    ]

    all_comp_rows = []
    scenario_summary_rows = []
    lstm_save_root = OUT_DIR / "optimized_models" / "lstm"
    bert_save_root = OUT_DIR / "optimized_models" / "bert"

    for sc_key, sc_title, sc_tag, num_cols, cat_cols, avg_col in scenarios:
        print(f"\n--- {sc_title} ---")
        fcols = num_cols + cat_cols

        # DummyClassifier baseline evaluated on exact train-derived thresholds
        q33_d, q67_d = compute_train_thresholds(df_dev[avg_col].to_numpy())
        y_dev_d = apply_thresholds(df_dev[avg_col].to_numpy(), q33_d, q67_d)
        y_test_d = apply_thresholds(df_test[avg_col].to_numpy(), q33_d, q67_d)
        dummy = DummyClassifier(strategy="stratified", random_state=SEED)
        dummy.fit(np.zeros((len(y_dev_d), 1)), y_dev_d)
        d_probs = dummy.predict_proba(np.zeros((len(y_test_d), 1)))
        d_metrics = compute_full_metrics(y_test_d, d_probs)

        lstm_res, _ = run_lstm_scenario(sc_key, df_dev, df_test, num_cols, cat_cols, avg_col, lstm_save_root)
        bert_res = run_bert_scenario(sc_key, df_dev, df_test, fcols, avg_col, bert_save_root)

        cms = {
            "Dummy_Stratified": d_metrics["confusion_matrix"],
            "Optimized_LSTM": lstm_res["test_metrics"]["confusion_matrix"],
            "Optimized_BERT": bert_res["test_metrics"]["confusion_matrix"],
        }

        sc_rows = [
            {
                "scenario": sc_key,
                "classification_type": sc_tag,
                "model": "Dummy_Stratified (Baseline)",
                "n_eval": d_metrics["n_samples"],
                "accuracy": d_metrics["accuracy"],
                "precision_macro": d_metrics["precision_macro"],
                "recall_macro": d_metrics["recall_macro"],
                "f1_macro": d_metrics["f1_macro"],
                "log_loss": d_metrics["log_loss"],
                "brier_score": d_metrics["brier_score"],
                "roc_auc_ovr_macro": d_metrics["roc_auc_ovr_macro"],
                "ece_10bin": d_metrics["ece_10bin"],
            },
            {
                "scenario": sc_key,
                "classification_type": sc_tag,
                "model": f"Optimized_LSTM ({lstm_res['best_config']})",
                "n_eval": lstm_res["test_metrics"]["n_samples"],
                "accuracy": lstm_res["test_metrics"]["accuracy"],
                "precision_macro": lstm_res["test_metrics"]["precision_macro"],
                "recall_macro": lstm_res["test_metrics"]["recall_macro"],
                "f1_macro": lstm_res["test_metrics"]["f1_macro"],
                "log_loss": lstm_res["test_metrics"]["log_loss"],
                "brier_score": lstm_res["test_metrics"]["brier_score"],
                "roc_auc_ovr_macro": lstm_res["test_metrics"]["roc_auc_ovr_macro"],
                "ece_10bin": lstm_res["test_metrics"]["ece_10bin"],
            },
            {
                "scenario": sc_key,
                "classification_type": sc_tag,
                "model": f"Optimized_BERT ({bert_res['best_config']})",
                "n_eval": bert_res["test_metrics"]["n_samples"],
                "accuracy": bert_res["test_metrics"]["accuracy"],
                "precision_macro": bert_res["test_metrics"]["precision_macro"],
                "recall_macro": bert_res["test_metrics"]["recall_macro"],
                "f1_macro": bert_res["test_metrics"]["f1_macro"],
                "log_loss": bert_res["test_metrics"]["log_loss"],
                "brier_score": bert_res["test_metrics"]["brier_score"],
                "roc_auc_ovr_macro": bert_res["test_metrics"]["roc_auc_ovr_macro"],
                "ece_10bin": bert_res["test_metrics"]["ece_10bin"],
            },
        ]

        if sc_key == "scenario_A_demographic":
            for orig_name in ("LSTM", "BERT"):
                om = official_metrics.get(orig_name, {})
                sc_rows.append(
                    {
                        "scenario": sc_key,
                        "classification_type": "official_saved_artifact",
                        "model": f"Original_{orig_name} (metrics.json)",
                        "n_eval": 7500,
                        "accuracy": round(float(om.get("accuracy", 0.0)), 6),
                        "precision_macro": round(float(om.get("precision_macro", 0.0)), 6),
                        "recall_macro": round(float(om.get("recall_macro", 0.0)), 6),
                        "f1_macro": round(float(om.get("f1_macro", 0.0)), 6),
                        "log_loss": None,
                        "brier_score": None,
                        "roc_auc_ovr_macro": None,
                        "ece_10bin": None,
                    }
                )

        payload = {
            "scenario": sc_key,
            "title": sc_title,
            "classification_type": sc_tag,
            "threshold_method": "train-derived quantile tertiles (computed on dev/train fold only)",
            "dummy_baseline": d_metrics,
            "optimized_lstm": lstm_res,
            "optimized_bert": bert_res,
        }
        save_scenario_outputs(OUT_DIR / sc_key, payload, sc_rows, cms)
        all_comp_rows.extend(sc_rows)
        scenario_summary_rows.append(
            {
                "scenario": sc_key,
                "classification_type": sc_tag,
                "dummy_accuracy": d_metrics["accuracy"],
                "lstm_accuracy": lstm_res["test_metrics"]["accuracy"],
                "lstm_f1_macro": lstm_res["test_metrics"]["f1_macro"],
                "bert_accuracy_cpu240": bert_res["test_metrics"]["accuracy"],
                "bert_f1_macro_cpu240": bert_res["test_metrics"]["f1_macro"],
            }
        )

    comp_dir = OUT_DIR / "comparison"
    comp_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(all_comp_rows).to_csv(comp_dir / "model_comparison.csv", index=False)
    pd.DataFrame(scenario_summary_rows).to_csv(comp_dir / "scenario_comparison.csv", index=False)

    print("\n=== PHASE 10 COMPLETE: SCENARIO COMPARISON ===")
    print(pd.DataFrame(scenario_summary_rows).to_string(index=False))


if __name__ == "__main__":
    main()
