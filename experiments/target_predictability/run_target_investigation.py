"""PHASE 7B — Target Predictability & Dataset Structure Investigation.

Strictly read-only on `data/egypt_education_dataset.csv`.
NEVER modifies original dataset, `academic_performance_artifacts/`, or Streamlit app.
All outputs are written to `experiments/target_predictability/`.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kstest, kurtosis, norm, skew
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.feature_selection import mutual_info_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold, StratifiedKFold, permutation_test_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "egypt_education_dataset.csv"
OUT_DIR = Path(__file__).resolve().parent
SEED = 42

SUBJ_ALL = [f"Subject_{i}" for i in range(1, 11)]
SUBJ_1_5 = [f"Subject_{i}" for i in range(1, 6)]
SUBJ_6_10 = [f"Subject_{i}" for i in range(6, 11)]
NUM_DEMO = ["Student Age"]
CAT_DEMO = ["Student year", "Father Degree", "Mother Degree", "Education Type"]
DEMO_COLS = NUM_DEMO + CAT_DEMO


def build_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    transformers = []
    if num_cols:
        transformers.append(
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                num_cols,
            )
        )
    if cat_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                cat_cols,
            )
        )
    return ColumnTransformer(transformers=transformers)


def eval_classification(X: pd.DataFrame, y: pd.Series, num_cols: list[str], cat_cols: list[str], est, cv: StratifiedKFold) -> dict:
    accs, f1s = [], []
    for tr, va in cv.split(X, y):
        pipe = Pipeline([("pre", build_preprocessor(num_cols, cat_cols)), ("clf", est)])
        pipe.fit(X.iloc[tr], y.iloc[tr])
        preds = pipe.predict(X.iloc[va])
        accs.append(float(accuracy_score(y.iloc[va], preds)))
        f1s.append(float(f1_score(y.iloc[va], preds, average="macro", zero_division=0)))
    return {
        "accuracy_mean": float(np.mean(accs)),
        "accuracy_std": float(np.std(accs)),
        "accuracy_folds": [round(x, 5) for x in accs],
        "f1_macro_mean": float(np.mean(f1s)),
        "f1_macro_std": float(np.std(f1s)),
        "f1_macro_folds": [round(x, 5) for x in f1s],
    }


def eval_regression(X: pd.DataFrame, y: pd.Series, num_cols: list[str], cat_cols: list[str], est, cv: KFold) -> dict:
    maes, rmses, r2s = [], [], []
    for tr, va in cv.split(X, y):
        pipe = Pipeline([("pre", build_preprocessor(num_cols, cat_cols)), ("reg", est)])
        pipe.fit(X.iloc[tr], y.iloc[tr])
        preds = pipe.predict(X.iloc[va])
        maes.append(float(mean_absolute_error(y.iloc[va], preds)))
        rmses.append(float(root_mean_squared_error(y.iloc[va], preds)))
        r2s.append(float(r2_score(y.iloc[va], preds)))
    return {
        "mae_mean": float(np.mean(maes)),
        "mae_std": float(np.std(maes)),
        "rmse_mean": float(np.mean(rmses)),
        "rmse_std": float(np.std(rmses)),
        "r2_mean": float(np.mean(r2s)),
        "r2_std": float(np.std(r2s)),
        "r2_folds": [round(x, 6) for x in r2s],
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH)
    df["avg_all"] = df[SUBJ_ALL].mean(axis=1)
    df["avg_6_10"] = df[SUBJ_6_10].mean(axis=1)
    df["target_all"] = pd.qcut(df["avg_all"].rank(method="first"), q=3, labels=[0, 1, 2]).astype(int)
    df["target_6_10"] = pd.qcut(df["avg_6_10"].rank(method="first"), q=3, labels=[0, 1, 2]).astype(int)

    # 1. Target Analysis
    q33, q67 = df["avg_all"].quantile([1 / 3, 2 / 3]).tolist()
    q33_610, q67_610 = df["avg_6_10"].quantile([1 / 3, 2 / 3]).tolist()
    target_ranges = {
        str(cls): {
            "count": int((df["target_all"] == cls).sum()),
            "min_avg_all": round(float(df.loc[df["target_all"] == cls, "avg_all"].min()), 4),
            "max_avg_all": round(float(df.loc[df["target_all"] == cls, "avg_all"].max()), 4),
        }
        for cls in (0, 1, 2)
    }
    monotonic_ok = (
        target_ranges["0"]["max_avg_all"] <= target_ranges["1"]["min_avg_all"] + 1e-9
        and target_ranges["1"]["max_avg_all"] <= target_ranges["2"]["min_avg_all"] + 1e-9
    )

    target_analysis = {
        "formula_target_all": "pd.qcut(df[Subject_1..10].mean(axis=1).rank(method='first'), q=3, labels=[0,1,2])",
        "avg_all_stats": {
            "mean": round(float(df["avg_all"].mean()), 4),
            "std": round(float(df["avg_all"].std()), 4),
            "min": round(float(df["avg_all"].min()), 4),
            "q33": round(float(q33), 4),
            "median": round(float(df["avg_all"].median()), 4),
            "q67": round(float(q67), 4),
            "max": round(float(df["avg_all"].max()), 4),
            "skewness": round(float(skew(df["avg_all"])), 4),
            "kurtosis_excess": round(float(kurtosis(df["avg_all"])), 4),
        },
        "avg_6_10_tertiles": {"q33": round(float(q33_610), 4), "q67": round(float(q67_610), 4)},
        "target_all_class_ranges": target_ranges,
        "monotonic_ordering_valid": bool(monotonic_ok),
    }

    # 2. Subject Relationship Analysis
    pearson_mat = df[SUBJ_ALL].corr(method="pearson").round(5)
    spearman_mat = df[SUBJ_ALL].corr(method="spearman").round(5)
    pearson_mat.to_csv(OUT_DIR / "pearson_subjects.csv")
    spearman_mat.to_csv(OUT_DIR / "spearman_subjects.csv")

    p_off = pearson_mat.to_numpy().copy()
    s_off = spearman_mat.to_numpy().copy()
    np.fill_diagonal(p_off, np.nan)
    np.fill_diagonal(s_off, np.nan)

    mi_reg = mutual_info_regression(df[SUBJ_1_5], df["avg_6_10"], random_state=SEED)
    subj_forensics = {}
    for col in SUBJ_ALL:
        vals = df[col]
        subj_forensics[col] = {
            "mean": round(float(vals.mean()), 4),
            "std": round(float(vals.std()), 4),
            "skew": round(float(skew(vals)), 4),
            "kurtosis_excess": round(float(kurtosis(vals)), 4),
            "unique_values": int(vals.nunique()),
            "pct_exact_20": round(float((vals == 20.0).mean() * 100), 3),
            "pct_exact_100": round(float((vals == 100.0).mean() * 100), 3),
        }

    # Compare Subject_1 interior values against N(75, 15) clipped at [20, 100]
    s1_vals = df["Subject_1"].to_numpy()
    def clipped_normal_cdf(x):
        return np.where(x < 20.0, 0.0, np.where(x >= 100.0, 1.0, norm.cdf(x, loc=75.0, scale=15.0)))
    ks_stat, ks_p = kstest(s1_vals, clipped_normal_cdf)

    subject_analysis = {
        "pearson_max_abs_offdiag": round(float(np.nanmax(np.abs(p_off))), 5),
        "pearson_mean_abs_offdiag": round(float(np.nanmean(np.abs(p_off))), 5),
        "spearman_max_abs_offdiag": round(float(np.nanmax(np.abs(s_off))), 5),
        "spearman_mean_abs_offdiag": round(float(np.nanmean(np.abs(s_off))), 5),
        "mutual_info_subj1_5_vs_avg_6_10": {
            col: round(float(v), 6) for col, v in zip(SUBJ_1_5, mi_reg)
        },
        "ks_test_subject1_vs_clipped_N75_15": {
            "ks_statistic": round(float(ks_stat), 5),
            "p_value": round(float(ks_p), 4),
            "note": (
                "High p-value / tiny KS statistic indicates Subject_1 is statistically consistent "
                "with independent draws from N(75, 15) clipped to [20, 100]."
            ),
        },
        "per_subject_forensics": subj_forensics,
    }

    # 3 & 4. Feature Predictability & Baseline Analysis (full 50,000 rows)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)

    clf_rows = []
    reg_rows = []

    task_specs = [
        ("A_Demo_to_target_all", DEMO_COLS, NUM_DEMO, CAT_DEMO, df["target_all"], None),
        ("B_Subj1_5_to_6_10", SUBJ_1_5, SUBJ_1_5, [], df["target_6_10"], df["avg_6_10"]),
        ("C_Demo_Plus_Subj1_5_to_6_10", DEMO_COLS + SUBJ_1_5, NUM_DEMO + SUBJ_1_5, CAT_DEMO, df["target_6_10"], df["avg_6_10"]),
    ]

    for task_name, cols, n_cols, c_cols, y_cls, y_reg in task_specs:
        print(f"Running classification: {task_name}...")
        X = df[cols]
        dummy_res = eval_classification(X, y_cls, n_cols, c_cols, DummyClassifier(strategy="stratified", random_state=SEED), skf)
        clf_rows.append({"task": task_name, "model": "Dummy_Stratified", "folds_beating_dummy": 0, **dummy_res})

        for mname, est in [
            ("LogisticRegression", LogisticRegression(C=1.0, max_iter=500)),
            ("HistGradientBoosting", HistGradientBoostingClassifier(max_iter=100, random_state=SEED)),
        ]:
            mres = eval_classification(X, y_cls, n_cols, c_cols, est, skf)
            beats = sum(a > d for a, d in zip(mres["accuracy_folds"], dummy_res["accuracy_folds"]))
            clf_rows.append({"task": task_name, "model": mname, "folds_beating_dummy": int(beats), **mres})

        if y_reg is not None:
            print(f"Running regression:     {task_name}...")
            dreg = eval_regression(X, y_reg, n_cols, c_cols, DummyRegressor(strategy="mean"), kf)
            reg_rows.append({"task": task_name, "model": "Dummy_Mean", "folds_beating_dummy": 0, **dreg})
            for mname, est in [
                ("Ridge", Ridge(alpha=1.0)),
                ("HistGradientBoostingRegressor", HistGradientBoostingRegressor(max_iter=100, random_state=SEED)),
            ]:
                rres = eval_regression(X, y_reg, n_cols, c_cols, est, kf)
                beats = sum(r > d for r, d in zip(rres["r2_folds"], dreg["r2_folds"]))
                reg_rows.append({"task": task_name, "model": mname, "folds_beating_dummy": int(beats), **rres})

    clf_df = pd.DataFrame(clf_rows)
    reg_df = pd.DataFrame(reg_rows)
    clf_df.to_csv(OUT_DIR / "classification_cv_results.csv", index=False)
    reg_df.to_csv(OUT_DIR / "regression_cv_results.csv", index=False)

    # 5. Permutation Tests (100 permutations on 10,000-row sample)
    rng = np.random.default_rng(SEED)
    idx_p = rng.choice(len(df), size=10000, replace=False)
    df_p = df.iloc[idx_p].reset_index(drop=True)

    print("Running permutation test A (LogReg classification, 100 perms)...")
    pipe_a = Pipeline([("pre", build_preprocessor(NUM_DEMO, CAT_DEMO)), ("clf", LogisticRegression(C=1.0, max_iter=500))])
    score_a, _, p_a = permutation_test_score(
        pipe_a, df_p[DEMO_COLS], df_p["target_all"], scoring="accuracy", cv=5, n_permutations=100, random_state=SEED, n_jobs=-1
    )

    print("Running permutation test C (Ridge regression R^2, 100 perms)...")
    pipe_c = Pipeline([("pre", build_preprocessor(NUM_DEMO + SUBJ_1_5, CAT_DEMO)), ("reg", Ridge(alpha=1.0))])
    score_c, _, p_c = permutation_test_score(
        pipe_c, df_p[DEMO_COLS + SUBJ_1_5], df_p["avg_6_10"], scoring="r2", cv=5, n_permutations=100, random_state=SEED, n_jobs=-1
    )

    perm_summary = {
        "Set_A_Demo_Classification": {
            "model": "LogisticRegression",
            "metric": "accuracy",
            "sample_size": 10000,
            "n_permutations": 100,
            "observed_score": round(float(score_a), 5),
            "p_value": round(float(p_a), 4),
            "significant_at_0_05": bool(p_a < 0.05),
        },
        "Set_C_Demo_Plus_Subj1_5_Regression": {
            "model": "Ridge",
            "metric": "r2",
            "sample_size": 10000,
            "n_permutations": 100,
            "observed_score": round(float(score_c), 6),
            "p_value": round(float(p_c), 4),
            "significant_at_0_05": bool(p_c < 0.05),
        },
        "limitation": (
            "Permutation tests run on a random 10,000-row subset with 100 permutations "
            "(minimum achievable p-value = 1/101 ≈ 0.0099)."
        ),
    }

    # 6. Data Quality summary
    data_quality = {
        "rows": int(len(df)),
        "exact_duplicate_rows": int(df.duplicated().sum()),
        "duplicate_feature_rows_demo_only": int(df[DEMO_COLS].duplicated().sum()),
        "duplicate_subject_rows_all10": int(df[SUBJ_ALL].duplicated().sum()),
        "unique_student_names": int(df["Student Name"].nunique()),
        "avg_pct_clipped_at_20": round(float(np.mean([v["pct_exact_20"] for v in subj_forensics.values()])), 3),
        "avg_pct_clipped_at_100": round(float(np.mean([v["pct_exact_100"] for v in subj_forensics.values()])), 3),
    }

    report = {
        "target_analysis": target_analysis,
        "subject_analysis": subject_analysis,
        "permutation_tests": perm_summary,
        "data_quality": data_quality,
    }
    with (OUT_DIR / "target_predictability_report.json").open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    print("\n=== TARGET ANALYSIS ===")
    print(json.dumps(target_analysis, indent=2))
    print("\n=== SUBJECT FORENSICS (KS test) ===")
    print(json.dumps(subject_analysis["ks_test_subject1_vs_clipped_N75_15"], indent=2))
    print("Pearson max/mean |r|:", subject_analysis["pearson_max_abs_offdiag"], "/", subject_analysis["pearson_mean_abs_offdiag"])
    print("Spearman max/mean |rho|:", subject_analysis["spearman_max_abs_offdiag"], "/", subject_analysis["spearman_mean_abs_offdiag"])
    print("\n=== CLASSIFICATION CV (n=50,000, 5 folds) ===")
    print(clf_df[["task", "model", "accuracy_mean", "accuracy_std", "f1_macro_mean", "folds_beating_dummy"]].round(5).to_string(index=False))
    print("\n=== REGRESSION CV (n=50,000, 5 folds) ===")
    print(reg_df[["task", "model", "mae_mean", "rmse_mean", "r2_mean", "r2_std", "folds_beating_dummy"]].round(5).to_string(index=False))
    print("\n=== PERMUTATION TESTS ===")
    print(json.dumps(perm_summary, indent=2))
    print("\n=== DATA QUALITY ===")
    print(json.dumps(data_quality, indent=2))


if __name__ == "__main__":
    main()
