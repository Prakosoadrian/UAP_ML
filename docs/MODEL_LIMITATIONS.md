# Model Limitations — EduPredict AI

1. **Weak Predictive Signal (~33.3% Accuracy)**:
   - Both production models (**LSTM**: `0.3374`, **BERT**: `0.3293`) perform near the balanced 3-class random baseline (`33.33%`).
   - Statistical audits (Phase 7A, 7B, 8, 10, 11) found near-zero linear correlations, non-significant chi-square/ANOVA tests (`p > 0.05`), and near-zero mutual information between available features and target tertiles.
2. **Demographic Space Overlap**:
   - The 5 demographic features form only `1,500` unique combinations across `50,000` rows (`48,500` rows share identical demographic profiles).
3. **Architecture–Data Mismatch**:
   - **LSTM** treats 16 tabular features as synthetic timesteps `(batch, 16, 1)` instead of real sequential observations.
   - **BERT** encodes short key–value text strings (`column: value ; ...`) instead of natural language.
4. **Class Bias & Uncalibrated Scores**:
   - Live Phase 9 LSTM evaluation (`n=7,500`) shows strong bias toward `Sedang` (`recall = 0.8420`) and `0.0000` recall on `Tinggi`.
   - Raw softmax scores are **not** post-hoc calibrated probabilities.
5. **Scenario C Target Overlap Warning**:
   - Phase 10 Scenario C (`95.91%` LSTM) uses `Subject_1–10` to classify `mean(Subject_1–10)` — it is strictly **`target-derived classification`**, NOT independent forecasting.
6. **Explainable AI Scope**:
   - Perturbation sensitivity quantifies model score responsiveness only — never causal effects on student academic outcomes.
7. **Responsible Use**:
   - Outputs must be used strictly as supplementary educational research estimates, never as the sole basis for academic decisions.
