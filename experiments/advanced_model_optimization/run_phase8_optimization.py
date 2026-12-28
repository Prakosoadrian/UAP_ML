"""PHASE 8 — Lightweight Advanced Model Optimization.

Strictly uses ONLY:
  1. Logistic Regression (baseline)
  2. Random Forest (<= 300 trees)
  3. CatBoost (<= 300 iterations, early stopping)
  4. BERT (existing saved artifact baseline + audit, NO retraining)
  + DummyClassifier (stratified evaluation baseline only, not a candidate)

Three strictly separated scenarios (full 50,000 rows, seed 42):
  A. Demographic-only:            5 demo -> target_all
  B. Early Academic Prediction:   5 demo + Subject_1..5 -> target_all
     (NOTE: mathematically overlaps 50% with target_all definition)
  C. Future Subject Prediction:   5 demo + Subject_1..5 -> target_6_10

Outputs written strictly to `experiments/advanced_model_optimization/`.
Original dataset, production artifacts, and Streamlit app are NEVER modified.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import BERT_MAX_LENGTH, BERT_MODEL_DIR, METADATA, METRICS_PATH, load_json_file

DATA_PATH = PROJECT_ROOT / "data" / "egypt_education_dataset.csv"
OUT_DIR = Path(__file__).resolve().parent
SEED = 42

SUBJ_ALL = [f"Subject_{i}" for i in range(1, 11)]
SUBJ_1_5 = [f"Subject_{i}" for i in range(1, 6)]
SUBJ_6_10 = [f"Subject_{i}" for i in range(6, 11)]
NUM_DEMO = ["Student Age"]
CAT_COLS = ["Student year", "Father Degree", "Mother Degree", "Education Type"]
DEMO_COLS = NUM_DEMO + CAT_COLS
LABEL_NAMES = ["Rendah", "Sedang", "Tinggi"]


def build_tertiles(series: pd.Series) -> pd.Series:
    return pd.qcut(series.rank(method="first"), q=3, labels=[0, 1, 2]).astype(int)


def make_sklearn_pre(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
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


def prepare_catboost_df(df: pd.DataFrame, num_cols: list[str], cat_cols: list[str], medians: dict[str, float]) -> pd.DataFrame:
    out = df[num_cols + cat_cols].copy()
    for c in num_cols:
        out[c] = out[c].fillna(medians[c]).astype(float)
    for c in cat_cols:
        out[c] = out[c].fillna("Unknown").astype(str)
    return out


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    rec_per_class = recall_score(y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_rendah": float(rec_per_class[0]),
        "recall_sedang": float(rec_per_class[1]),
        "recall_tinggi": float(rec_per_class[2]),
    }


def cv_sklearn_grid(
    X_dev: pd.DataFrame,
    y_dev: pd.Series,
    num_cols: list[str],
    cat_cols: list[str],
    grid: list[tuple[str, dict]],
    builder,
    cv: StratifiedKFold,
) -> tuple[str, dict, dict, dict]:
    """Run lightweight 5-fold CV over <= 10 configs; return best config by Macro F1."""
    best_name = ""
    best_params: dict = {}
    best_cv: dict = {}
    best_f1 = -1.0
    all_trials: dict = {}

    for cname, params in grid:
        metrics_list = []
        for tr, va in cv.split(X_dev, y_dev):
            pipe = Pipeline([("pre", make_sklearn_pre(num_cols, cat_cols)), ("clf", builder(params))])
            pipe.fit(X_dev.iloc[tr], y_dev.iloc[tr])
            preds = pipe.predict(X_dev.iloc[va])
            metrics_list.append(compute_metrics(y_dev.iloc[va].to_numpy(), preds))
        agg = {}
        for k in ("accuracy", "precision_macro", "recall_macro", "f1_macro"):
            vals = [m[k] for m in metrics_list]
            agg[f"{k}_mean"] = float(np.mean(vals))
            agg[f"{k}_std"] = float(np.std(vals))
        all_trials[cname] = {"params": params, **agg}
        if agg["f1_macro_mean"] > best_f1:
            best_f1 = agg["f1_macro_mean"]
            best_name, best_params, best_cv = cname, params, agg
    return best_name, best_params, best_cv, all_trials


def cv_catboost_grid(
    X_dev: pd.DataFrame,
    y_dev: pd.Series,
    num_cols: list[str],
    cat_cols: list[str],
    grid: list[tuple[str, dict]],
    cv: StratifiedKFold,
) -> tuple[str, dict, dict, dict]:
    """Run lightweight 5-fold CV for CatBoost (<= 300 iterations, early stopping)."""
    best_name = ""
    best_params: dict = {}
    best_cv: dict = {}
    best_f1 = -1.0
    all_trials: dict = {}

    for cname, params in grid:
        metrics_list = []
        for tr, va in cv.split(X_dev, y_dev):
            medians = {c: float(X_dev.iloc[tr][c].median()) for c in num_cols}
            X_tr_cb = prepare_catboost_df(X_dev.iloc[tr], num_cols, cat_cols, medians)
            X_va_cb = prepare_catboost_df(X_dev.iloc[va], num_cols, cat_cols, medians)
            tr_pool = Pool(X_tr_cb, y_dev.iloc[tr], cat_features=cat_cols)
            va_pool = Pool(X_va_cb, y_dev.iloc[va], cat_features=cat_cols)
            model = CatBoostClassifier(
                loss_function="MultiClass",
                eval_metric="MultiClass",
                random_seed=SEED,
                early_stopping_rounds=40,
                verbose=False,
                thread_count=4,
                **params,
            )
            model.fit(tr_pool, eval_set=va_pool, use_best_model=True)
            preds = model.predict(va_pool).reshape(-1).astype(int)
            metrics_list.append(compute_metrics(y_dev.iloc[va].to_numpy(), preds))

        agg = {}
        for k in ("accuracy", "precision_macro", "recall_macro", "f1_macro"):
            vals = [m[k] for m in metrics_list]
            agg[f"{k}_mean"] = float(np.mean(vals))
            agg[f"{k}_std"] = float(np.std(vals))
        all_trials[cname] = {"params": params, **agg}
        if agg["f1_macro_mean"] > best_f1:
            best_f1 = agg["f1_macro_mean"]
            best_name, best_params, best_cv = cname, params, agg
    return best_name, best_params, best_cv, all_trials


def audit_bert() -> dict:
    """Audit existing saved BERT artifact configuration without retraining."""
    metrics_json = load_json_file(METRICS_PATH)
    bert_cfg = load_json_file(BERT_MODEL_DIR / "config.json")
    tok_cfg = load_json_file(BERT_MODEL_DIR / "tokenizer_config.json")
    training_info: dict = {}
    args_path = BERT_MODEL_DIR / "training_args.bin"
    if args_path.exists():
        try:
            import torch

            args = torch.load(args_path, map_location="cpu", weights_only=False)
            for k in (
                "learning_rate",
                "per_device_train_batch_size",
                "per_device_eval_batch_size",
                "num_train_epochs",
                "weight_decay",
                "warmup_ratio",
                "seed",
            ):
                if hasattr(args, k):
                    val = getattr(args, k)
                    training_info[k] = float(val) if isinstance(val, (int, float)) else str(val)
        except Exception as exc:
            training_info["read_error"] = str(exc)

    return {
        "architecture": bert_cfg.get("architectures", ["BertForSequenceClassification"]),
        "checkpoint": METADATA.get("bert_checkpoint", "bert-base-uncased"),
        "text_serialization": METADATA.get("text_serialization", ""),
        "tokenizer_class": tok_cfg.get("tokenizer_class", "BertTokenizer"),
        "do_lower_case": tok_cfg.get("do_lower_case", True),
        "max_length": BERT_MAX_LENGTH,
        "classifier_labels": bert_cfg.get("id2label", {}),
        "training_args": training_info,
        "saved_artifact_metrics": metrics_json.get("BERT", {}),
        "retrained": False,
        "audit_note": (
            "Saved BERT artifact performs near 33% baseline (accuracy 0.3293, macro F1 0.2560). "
            "Retraining BERT on the same 5 demographic features is unnecessary and computationally "
            "inefficient because Phase 7A/7B confirmed near-zero predictive signal."
        ),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH)
    df["target_all"] = build_tertiles(df[SUBJ_ALL].mean(axis=1))
    df["target_6_10"] = build_tertiles(df[SUBJ_6_10].mean(axis=1))

    scenarios = [
        ("A_Demographic_Only", DEMO_COLS, NUM_DEMO, CAT_COLS, df["target_all"],
         "5 demographic features -> target_all (matches saved BERT/LSTM artifact task)."),
        ("B_Early_Academic", DEMO_COLS + SUBJ_1_5, NUM_DEMO + SUBJ_1_5, CAT_COLS, df["target_all"],
         "5 demo + Subject_1..5 -> target_all. CAUTION: Subject_1..5 are 50% of target_all's mean formula (mathematical overlap, NOT comparable to A/C)."),
        ("C_Future_Subject", DEMO_COLS + SUBJ_1_5, NUM_DEMO + SUBJ_1_5, CAT_COLS, df["target_6_10"],
         "5 demo + Subject_1..5 -> target_6_10 (strictly non-overlapping future-subject prediction)."),
    ]

    lr_grid = [
        ("LR_C0.05", {"C": 0.05}),
        ("LR_C0.5", {"C": 0.5}),
        ("LR_C2.0", {"C": 2.0}),
    ]
    rf_grid = [
        ("RF_150_d8", {"n_estimators": 150, "max_depth": 8, "min_samples_leaf": 10}),
        ("RF_250_d12", {"n_estimators": 250, "max_depth": 12, "min_samples_leaf": 5}),
        ("RF_300_d6", {"n_estimators": 300, "max_depth": 6, "min_samples_leaf": 20}),
    ]
    cb_grid = [
        ("CB_200_d4_lr0.05", {"iterations": 200, "depth": 4, "learning_rate": 0.05}),
        ("CB_300_d6_lr0.05", {"iterations": 300, "depth": 6, "learning_rate": 0.05}),
        ("CB_250_d5_lr0.08", {"iterations": 250, "depth": 5, "learning_rate": 0.08}),
    ]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    bert_audit = audit_bert()

    comparison_rows = []
    cm_store: dict[str, list[list[int]]] = {}
    fi_rows = []
    summary_scenarios: dict = {}

    for sc_name, cols, num_cols, cat_cols, y_full, sc_note in scenarios:
        print(f"\n=== SCENARIO: {sc_name} ===")
        X_dev, X_test, y_dev, y_test = train_test_split(
            df[cols], y_full, test_size=0.20, stratify=y_full, random_state=SEED
        )
        X_dev, X_test = X_dev.reset_index(drop=True), X_test.reset_index(drop=True)
        y_dev, y_test = y_dev.reset_index(drop=True), y_test.reset_index(drop=True)

        sc_trials = {}

        # Reference DummyClassifier (baseline only, not a candidate)
        d_name, _, d_cv, _ = cv_sklearn_grid(
            X_dev, y_dev, num_cols, cat_cols,
            [("Dummy_Stratified", {})],
            lambda p: DummyClassifier(strategy="stratified", random_state=SEED),
            cv,
        )
        d_pipe = Pipeline([("pre", make_sklearn_pre(num_cols, cat_cols)), ("clf", DummyClassifier(strategy="stratified", random_state=SEED))])
        d_pipe.fit(X_dev, y_dev)
        d_preds = d_pipe.predict(X_test)
        d_test = compute_metrics(y_test.to_numpy(), d_preds)
        cm_store[f"{sc_name}__Dummy_Stratified"] = confusion_matrix(y_test, d_preds, labels=[0, 1, 2]).tolist()
        comparison_rows.append({"scenario": sc_name, "model": "Dummy_Stratified (Baseline)", "best_config": d_name, **d_cv, **{f"test_{k}": v for k, v in d_test.items()}})

        # 1. Logistic Regression
        print(f"  [{sc_name}] Tuning Logistic Regression (3 configs, 5-fold CV)...")
        lr_name, lr_params, lr_cv, lr_trials = cv_sklearn_grid(
            X_dev, y_dev, num_cols, cat_cols, lr_grid,
            lambda p: LogisticRegression(max_iter=500, **p),
            cv,
        )
        sc_trials["LogisticRegression"] = lr_trials
        lr_pipe = Pipeline([("pre", make_sklearn_pre(num_cols, cat_cols)), ("clf", LogisticRegression(max_iter=500, **lr_params))])
        lr_pipe.fit(X_dev, y_dev)
        lr_preds = lr_pipe.predict(X_test)
        lr_test = compute_metrics(y_test.to_numpy(), lr_preds)
        cm_store[f"{sc_name}__LogisticRegression"] = confusion_matrix(y_test, lr_preds, labels=[0, 1, 2]).tolist()
        comparison_rows.append({"scenario": sc_name, "model": "LogisticRegression", "best_config": lr_name, **lr_cv, **{f"test_{k}": v for k, v in lr_test.items()}})

        # 2. Random Forest (<= 300 trees)
        print(f"  [{sc_name}] Tuning Random Forest (3 configs, <=300 trees, 5-fold CV)...")
        rf_name, rf_params, rf_cv, rf_trials = cv_sklearn_grid(
            X_dev, y_dev, num_cols, cat_cols, rf_grid,
            lambda p: RandomForestClassifier(random_state=SEED, n_jobs=4, **p),
            cv,
        )
        sc_trials["RandomForest"] = rf_trials
        rf_pipe = Pipeline([("pre", make_sklearn_pre(num_cols, cat_cols)), ("clf", RandomForestClassifier(random_state=SEED, n_jobs=4, **rf_params))])
        rf_pipe.fit(X_dev, y_dev)
        rf_preds = rf_pipe.predict(X_test)
        rf_test = compute_metrics(y_test.to_numpy(), rf_preds)
        cm_store[f"{sc_name}__RandomForest"] = confusion_matrix(y_test, rf_preds, labels=[0, 1, 2]).tolist()
        comparison_rows.append({"scenario": sc_name, "model": "RandomForest", "best_config": rf_name, **rf_cv, **{f"test_{k}": v for k, v in rf_test.items()}})

        rf_feat_names = list(rf_pipe.named_steps["pre"].get_feature_names_out())
        for fname, imp in zip(rf_feat_names, rf_pipe.named_steps["clf"].feature_importances_):
            fi_rows.append({"scenario": sc_name, "model": "RandomForest", "feature": fname, "importance": float(imp)})

        # 3. CatBoost (<= 300 iterations, early stopping)
        print(f"  [{sc_name}] Tuning CatBoost (3 configs, <=300 iters, 5-fold CV)...")
        cb_name, cb_params, cb_cv, cb_trials = cv_catboost_grid(
            X_dev, y_dev, num_cols, cat_cols, cb_grid, cv
        )
        sc_trials["CatBoost"] = cb_trials
        # Hold out 10% of dev solely for early stopping when fitting final CatBoost
        X_cb_tr, X_cb_es, y_cb_tr, y_cb_es = train_test_split(
            X_dev, y_dev, test_size=0.10, stratify=y_dev, random_state=SEED
        )
        medians_final = {c: float(X_cb_tr[c].median()) for c in num_cols}
        cb_model = CatBoostClassifier(
            loss_function="MultiClass",
            eval_metric="MultiClass",
            random_seed=SEED,
            early_stopping_rounds=40,
            verbose=False,
            thread_count=4,
            **cb_params,
        )
        cb_model.fit(
            Pool(prepare_catboost_df(X_cb_tr, num_cols, cat_cols, medians_final), y_cb_tr, cat_features=cat_cols),
            eval_set=Pool(prepare_catboost_df(X_cb_es, num_cols, cat_cols, medians_final), y_cb_es, cat_features=cat_cols),
            use_best_model=True,
        )
        cb_preds = cb_model.predict(
            Pool(prepare_catboost_df(X_test, num_cols, cat_cols, medians_final), cat_features=cat_cols)
        ).reshape(-1).astype(int)
        cb_test = compute_metrics(y_test.to_numpy(), cb_preds)
        cm_store[f"{sc_name}__CatBoost"] = confusion_matrix(y_test, cb_preds, labels=[0, 1, 2]).tolist()
        comparison_rows.append({"scenario": sc_name, "model": "CatBoost", "best_config": cb_name, **cb_cv, **{f"test_{k}": v for k, v in cb_test.items()}})

        for fname, imp in zip(num_cols + cat_cols, cb_model.get_feature_importance()):
            fi_rows.append({"scenario": sc_name, "model": "CatBoost", "feature": fname, "importance": float(imp)})

        # 4. Saved BERT baseline reference for Scenario A only (exact same task)
        if sc_name == "A_Demographic_Only":
            bm = bert_audit["saved_artifact_metrics"]
            comparison_rows.append(
                {
                    "scenario": sc_name,
                    "model": "BERT (Saved Artifact)",
                    "best_config": "saved_bert_base_uncased",
                    "accuracy_mean": float(bm.get("accuracy", 0.0)),
                    "accuracy_std": 0.0,
                    "precision_macro_mean": float(bm.get("precision_macro", 0.0)),
                    "precision_macro_std": 0.0,
                    "recall_macro_mean": float(bm.get("recall_macro", 0.0)),
                    "recall_macro_std": 0.0,
                    "f1_macro_mean": float(bm.get("f1_macro", 0.0)),
                    "f1_macro_std": 0.0,
                    "test_accuracy": float(bm.get("accuracy", 0.0)),
                    "test_precision_macro": float(bm.get("precision_macro", 0.0)),
                    "test_recall_macro": float(bm.get("recall_macro", 0.0)),
                    "test_f1_macro": float(bm.get("f1_macro", 0.0)),
                    "test_recall_rendah": np.nan,
                    "test_recall_sedang": np.nan,
                    "test_recall_tinggi": np.nan,
                }
            )

        summary_scenarios[sc_name] = {
            "note": sc_note,
            "dev_rows": int(len(X_dev)),
            "test_rows": int(len(X_test)),
            "best_configs": {
                "LogisticRegression": lr_name,
                "RandomForest": rf_name,
                "CatBoost": cb_name,
            },
            "cv_trials": sc_trials,
        }

    comp_df = pd.DataFrame(comparison_rows)
    comp_df.to_csv(OUT_DIR / "model_comparison.csv", index=False)

    fi_df = pd.DataFrame(fi_rows).sort_values(["scenario", "model", "importance"], ascending=[True, True, False])
    fi_df.to_csv(OUT_DIR / "feature_importance.csv", index=False)

    with (OUT_DIR / "confusion_matrices.json").open("w", encoding="utf-8") as fh:
        json.dump({"labels": LABEL_NAMES, "matrices": cm_store}, fh, indent=2)

    summary = {
        "seed": SEED,
        "total_rows": int(len(df)),
        "split": "80% dev (40,000) / 20% untouched test (10,000), Stratified 5-Fold CV on dev",
        "scenarios": summary_scenarios,
        "bert_audit": bert_audit,
    }
    with (OUT_DIR / "experiment_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print("\n=== FINAL MODEL COMPARISON (Untouched Test Set + 5-Fold CV Dev Mean) ===")
    cols_show = ["scenario", "model", "best_config", "accuracy_mean", "f1_macro_mean", "test_accuracy", "test_f1_macro"]
    print(comp_df[cols_show].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
