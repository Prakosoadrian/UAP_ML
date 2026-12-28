# Production Readiness Checklist (PHASE 12)

- [x] Original LSTM (`lstm_model.keras`, `lstm_preprocessor.joblib`) intact & unmodified
- [x] Original BERT (`bert_model/`) intact & unmodified
- [x] Original dataset (`data/egypt_education_dataset.csv`) intact & unmodified
- [x] Inference parity verified (`BERT max_diff = 0.0`, `LSTM max_diff = 0.0`)
- [x] Probabilities finite, sum to `1.0`, `argmax` matches `predicted_id`
- [x] BERT operates independently if LSTM is unavailable
- [x] Invalid user input rejected cleanly via `validate_student_input()`
- [x] Unit tests passing (`9/9 OK`)
- [x] `compileall` clean across `app.py src pages tests`
- [x] Production docs created in `docs/`
- [x] Large BERT weights (`417.67 MB`) excluded from Git via `.gitignore`
- [ ] **NOT TESTED**: Live Streamlit Community Cloud deployment with Hugging Face Hub secret
- [ ] **NOT TESTED**: Physical mobile/tablet browser viewport inspection
