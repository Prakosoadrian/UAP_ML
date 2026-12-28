# Explainable AI Validation (PHASE 12D)

- **Method**: Exact Feature Perturbation (Counterfactual Sensitivity) via live forward passes on both **LSTM** and **BERT** (optional `LIME TextExplainer` when `lime` is installed).
- **Non-Causal Framing Verified**:
  - `pages/4_Explainable_AI.py` explicitly labels shifts as *"Mean Score Shift (percentage points)"* and *"Local Feature Sensitivity"*.
  - Methodology note explicitly states: *"Reflects model sensitivity only — not causal impact on student outcomes."*
- **No Fabricated Importance**: Every bar and table value is computed directly from live model forward passes.
- **Limitation Disclosed**: Because model outputs cluster tightly near `33.3%`, perturbation deltas are tiny (order of `0.001–0.1 pp`), reflecting weak underlying signal rather than confident explanations.
