"""PHASE 7A — Missing Value Preprocessing & Impact Analysis.

Compares:
  A) Most-frequent categorical imputation (matches original LSTM preprocessor pipeline)
  B) Explicit "Unknown" categorical imputation (preserves missingness as a category)

Strictly read-only on `data/egypt_education_dataset.csv` and NEVER touches
`academic_performance_artifacts/` or production application files.
All outputs are written to `experiments/missing_value_analysis/`.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "egypt_education_dataset.csv"
OUT_DIR = Path(__file__).resolve().parent
SEED = 42

NUM_COLS = ["Student Age"]
CAT_COLS = ["Student year", "Father Degree", "Mother Degree", "Education Type"]
FEATURE_COLS = NUM_COLS + CAT_COLS
SUBJ_COLS = [f"Subject_{i}" for i in range(1, 11)]
LABEL_NAMES = ["Rendah", "Sedang", "Tinggi"]


def build_tertile_target(df: pd.DataFrame) -> pd.Series:
    avg_all = df[SUBJ_COLS].mean(axis=1)
    return pd.qcut(avg_all.rank(method="first"), q=3, labels=[0, 1, 2]).astype(int)


def make_pipeline_clf(strategy: str, estimator) -> Pipeline:
    """Build leakage-free sklearn Pipeline with imputer fit inside each CV fold."""
    if strategy == "most_frequent":
        cat_imputer = SimpleImputer(strategy="most_frequent")
    elif strategy == "constant_unknown":
        cat_imputer = SimpleImputer(strategy="constant", fill_value="Unknown")
    else:
        raise ValueError(f"Unsupported strategy: {strategy}")

    pre = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                NUM_COLS,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", cat_imputer),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                CAT_COLS,
            ),
        ]
    )
    return Pipeline([("pre", pre), ("clf", estimator)])


def evaluate_5fold(X: pd.DataFrame, y: pd.Series, strategy: str, estimator, cv: StratifiedKFold) -> tuple[dict, list[list[int]]]:
    accs, precs, recs, f1s = [], [], [], []
    oof_preds = np.zeros(len(y), dtype=int)

    for train_idx, val_idx in cv.split(X, y):
        pipe = make_pipeline_clf(strategy, estimator)
        pipe.fit(X.iloc[train_idx], y.iloc[train_idx])
        preds = pipe.predict(X.iloc[val_idx])
        oof_preds[val_idx] = preds

        accs.append(accuracy_score(y.iloc[val_idx], preds))
        precs.append(precision_score(y.iloc[val_idx], preds, average="macro", zero_division=0))
        recs.append(recall_score(y.iloc[val_idx], preds, average="macro", zero_division=0))
        f1s.append(f1_score(y.iloc[val_idx], preds, average="macro", zero_division=0))

    cm = confusion_matrix(y, oof_preds, labels=[0, 1, 2]).tolist()
    return (
        {
            "accuracy_mean": float(np.mean(accs)),
            "accuracy_std": float(np.std(accs)),
            "precision_macro_mean": float(np.mean(precs)),
            "precision_macro_std": float(np.std(precs)),
            "recall_macro_mean": float(np.mean(recs)),
            "recall_macro_std": float(np.std(recs)),
            "f1_macro_mean": float(np.mean(f1s)),
            "f1_macro_std": float(np.std(f1s)),
        },
        cm,
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df_raw = pd.read_csv(DATA_PATH)
    rows_before, cols_before = df_raw.shape
    missing_before = {col: int(df_raw[col].isna().sum()) for col in df_raw.columns}
    cat_dist_before = {
        col: df_raw[col].fillna("<NaN>").value_counts().sort_index().to_dict()
        for col in CAT_COLS
    }

    y_before = build_tertile_target(df_raw)

    # Create explicit in-memory "Unknown"-filled copy for validation check only
    df_unknown = df_raw.copy()
    for col in CAT_COLS:
        df_unknown[col] = df_unknown[col].fillna("Unknown")
    for col in NUM_COLS:
        if df_unknown[col].isna().any():
            df_unknown[col] = df_unknown[col].fillna(df_unknown[col].median())

    y_after = build_tertile_target(df_unknown)
    target_identical = bool(np.array_equal(y_before.to_numpy(), y_after.to_numpy()))
    subjects_identical = bool(df_raw[SUBJ_COLS].equals(df_unknown[SUBJ_COLS]))
    missing_after_features = {col: int(df_unknown[col].isna().sum()) for col in FEATURE_COLS}
    cat_dist_after = {
        col: df_unknown[col].value_counts().sort_index().to_dict()
        for col in CAT_COLS
    }

    # Test whether missingness itself correlates with target_all
    missingness_tests = {}
    for col in ("Father Degree", "Mother Degree"):
        is_missing = df_raw[col].isna().map({True: "Missing", False: "Observed"})
        ct = pd.crosstab(is_missing, y_before)
        chi2, p_val, dof, _ = chi2_contingency(ct)
        missingness_tests[col] = {
            "missing_count": int(df_raw[col].isna().sum()),
            "missing_pct": round(float(df_raw[col].isna().mean() * 100), 2),
            "chi2_missing_vs_target": round(float(chi2), 4),
            "dof": int(dof),
            "p_value": round(float(p_val), 4),
        }

    # Save audit JSON
    audit = {
        "rows_before": int(rows_before),
        "cols_before": int(cols_before),
        "rows_after": int(df_unknown.shape[0]),
        "cols_after": int(df_unknown.shape[1]),
        "name_excluded_from_features": "Student Name" not in FEATURE_COLS,
        "subjects_unchanged": subjects_identical,
        "target_identical": target_identical,
        "missing_before": missing_before,
        "missing_after_features": missing_after_features,
        "category_distribution_before": cat_dist_before,
        "category_distribution_after_unknown": cat_dist_after,
        "missingness_vs_target_tests": missingness_tests,
    }
    with (OUT_DIR / "missing_value_audit.json").open("w", encoding="utf-8") as fh:
        json.dump(audit, fh, indent=2)

    # Identical 5-fold Stratified CV on FULL 50,000 rows (leakage-free pipelines)
    X_raw = df_raw[FEATURE_COLS]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    strategies = [
        ("A_MostFrequent_InPipeline", "most_frequent"),
        ("B_Unknown_Category", "constant_unknown"),
    ]
    models = [
        ("Dummy_Stratified", DummyClassifier(strategy="stratified", random_state=SEED)),
        ("LogisticRegression", LogisticRegression(C=1.0, max_iter=500)),
        ("HistGradientBoosting", HistGradientBoostingClassifier(max_iter=100, random_state=SEED)),
    ]

    rows = []
    cms = {}
    for strat_label, strat_key in strategies:
        for model_name, est in models:
            print(f"Evaluating {strat_label} | {model_name} (n=50,000, 5-fold CV)...")
            metrics, cm = evaluate_5fold(X_raw, y_before, strat_key, est, cv)
            rows.append({"strategy": strat_label, "model": model_name, **metrics})
            cms[f"{strat_label}__{model_name}"] = cm

    res_df = pd.DataFrame(rows)
    res_df.to_csv(OUT_DIR / "impact_comparison_cv.csv", index=False)
    with (OUT_DIR / "confusion_matrices.json").open("w", encoding="utf-8") as fh:
        json.dump({"labels": LABEL_NAMES, "matrices": cms}, fh, indent=2)

    print("\n=== VALIDATION CHECKS ===")
    print(f"Rows: {rows_before} -> {df_unknown.shape[0]}")
    print(f"Father Degree missing: {missing_before['Father Degree']} -> {missing_after_features['Father Degree']}")
    print(f"Mother Degree missing: {missing_before['Mother Degree']} -> {missing_after_features['Mother Degree']}")
    print(f"Target identical: {target_identical} | Subjects unchanged: {subjects_identical}")
    print("Missingness vs target chi2:", json.dumps(missingness_tests, indent=2))
    print("\n=== 5-FOLD STRATIFIED CV IMPACT COMPARISON (n=50,000) ===")
    print(res_df.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
