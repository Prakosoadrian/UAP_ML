# Model Performance Audit (PHASE 12C)

- **Production Reference (`metrics.json`, untouched)**:
  - **LSTM**: `Accuracy = 0.3374`, `Precision Macro = 0.2297`, `Recall Macro = 0.3374`, `Macro F1 = 0.2389`
  - **BERT**: `Accuracy = 0.3293`, `Precision Macro = 0.2190`, `Recall Macro = 0.3293`, `Macro F1 = 0.2560`
- **Page Separation Verified**:
  - `1_Overview.py` & `3_Model_Comparison.py` display official saved metrics strictly separated from `experiments/model_optimization/` (**Optimization Experiments (Separate)**).
  - Phase 8, Phase 10, and Phase 11 experimental outputs remain strictly isolated inside `experiments/` and are **never** merged into production metrics.
  - Phase 10 Scenario C (`95.91%` LSTM) is strictly labeled **`target-derived classification`** (100% mathematical overlap), never claimed as independent forecasting.
- **Transparency**:
  - Near-baseline performance (`~33.3%` vs balanced 3-class random baseline `33.33%`) is disclosed explicitly across Overview, Student Prediction, Model Comparison, Model Information, About EduPredict, and Data Signal Audit.
