# Final Model Validation — EduPredict AI

## Production Artifacts (Unmodified)
Directory: `academic_performance_artifacts/academic_performance_artifacts/`

- **LSTM**: `lstm_model.keras` (`Keras 3.15.1` Sequential, input shape `[None, 16, 1]`) + `lstm_preprocessor.joblib` (`scikit-learn 1.6.1`)
- **BERT**: `bert_model/` (`bert-base-uncased`, `BertForSequenceClassification`, `model.safetensors`, `max_length = 128`)
- **Metadata & Metrics**: `label_mapping.json`, `metadata.json`, `metrics.json`, `model_comparison.csv`

## Canonical Schema & Label Mapping
- **Features (5)**: `Student Age`, `Student year`, `Father Degree`, `Mother Degree`, `Education Type`
- **Target-Only Columns**: `Subject_1`–`Subject_10` (excluded from production inference)
- **Labels**: `0 = Rendah`, `1 = Sedang`, `2 = Tinggi`

## Official Saved Metrics (`metrics.json`)
| Model | Accuracy | Precision Macro | Recall Macro | Macro F1 |
|---|---:|---:|---:|---:|
| **LSTM** | `0.3374` | `0.2297` | `0.3374` | `0.2389` |
| **BERT** | `0.3293` | `0.2190` | `0.3293` | `0.2560` |

## Separate Experimental Analyses (Non-Production)
- **Phase 8** (`experiments/advanced_model_optimization/`): Logistic Regression, Random Forest, CatBoost comparison across Scenarios A, B, and C.
- **Phase 10** (`experiments/phase_10_optimization/`): Controlled LSTM & BERT optimization; Scenario C (`95.91%` LSTM) is strictly `target-derived classification` (100% mathematical overlap).
- **Phase 11** (`experiments/phase_11_deep_audit/`): Gradient/weight flow probes confirming data signal limits cause ~`33.3%` accuracy and single-class collapse, not implementation bugs.
