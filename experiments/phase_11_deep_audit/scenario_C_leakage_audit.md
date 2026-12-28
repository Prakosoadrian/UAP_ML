# Scenario C Leakage Audit (`target-derived classification`)

- **Observed Phase 10 LSTM Results**: `Accuracy = 0.9591`, `Macro F1 = 0.959031`, `Log Loss = 0.096424`, `Brier = 0.059555`
- **Exact `(Subject_1, Subject_2)` Pair Overlap Between Dev and Test**: `1`
- **Student Name Used?**: **NO** (excluded from all feature lists).
- **Thresholds Computed From Dev Set Only?**: **YES** (`q33 = 72.7792`, `q67 = 76.7230`).
- **Preprocessor Fit On Training Set Only?**: **YES**.
- **Root Cause of `95.91%` Accuracy**: **100% mathematical target overlap** — all 10 input scores (`Subject_1..10`) are the exact terms averaged to create `target_all`.
- **Classification Label**: Strictly **`target-derived classification`**, NOT independent forecasting.
