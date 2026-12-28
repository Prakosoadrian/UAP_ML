# Production Readiness Guide — EduPredict AI

## Status: **PASS WITH LIMITATIONS**

The application is structurally, functionally, and operationally ready for portfolio/academic deployment using **Streamlit Community Cloud + Hugging Face Hub**. Predictive accuracy remains near the `33.33%` balanced 3-class baseline (documented transparently across the UI and docs).

## Runtime Architecture
- **Entrypoint**: `app.py` (`st.navigation`, 8 pages)
- **Core Modules**: `src/config.py`, `src/model_loader.py`, `src/preprocessing.py`, `src/prediction.py`, `src/evaluation.py`, `src/explainability.py`, `src/signal_audit.py`, `src/data_loader.py`, `src/visualization.py`, `src/ui.py`
- **Caching**: `st.cache_resource` for model bundles, `st.cache_data` for audit JSON/CSV files.

## Dependencies (`requirements.txt`)
- `streamlit>=1.38.0`, `pandas>=2.2.0`, `numpy>=1.26.0`, `plotly>=5.22.0`, `joblib>=1.4.0`
- `scikit-learn==1.6.1` (pinned to match saved `lstm_preprocessor.joblib`)
- `torch>=2.2.0`, `transformers>=4.45.0`, `safetensors>=0.4.3`, `huggingface-hub>=0.25.0`
- `keras>=3.5.0`, `h5py>=3.10.0` (loads `.keras` using PyTorch backend without requiring TensorFlow)

## Deployment Configuration (Streamlit Community Cloud)
1. Host `bert_model/` weights (`model.safetensors`, `417.67 MB`) on Hugging Face Hub (excluded from Git via `.gitignore`).
2. Connect GitHub repository `Prakosoadrian/UAP_ML`, branch `main`, entrypoint `app.py`.
3. Add Streamlit Secret:
   ```toml
   EDUPREDICT_HF_BERT_REPO = "your-username/edupredict-bert"
   ```

## Fault Handling
- If **LSTM** fails to load, the sidebar marks `LSTM: Unavailable`, the Student Prediction dropdown hides LSTM cleanly, and **BERT** continues running without crashing the app.
- If **BERT** weights are missing locally and no HF Hub secret is set, `model_loader.py` returns a clear `ModelBundle(available=False)` message without Python tracebacks.
- Invalid user inputs are rejected via `validate_student_input()` before inference.

## Local Run & Verification
```powershell
python -m unittest discover -s tests -v
python -m compileall -q app.py src pages tests
streamlit run app.py
```
