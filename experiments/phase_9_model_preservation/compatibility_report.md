# Compatibility Report (PHASE 9)

- **Python**: `3.12.3`
- **Platform**: `Windows-11-10.0.26300-SP0`

| Package | Version |
|---|---|
| `streamlit` | `1.66.1` |
| `pandas` | `3.0.3` |
| `numpy` | `2.3.5` |
| `sklearn` | `1.9.0` |
| `joblib` | `1.5.3` |
| `torch` | `2.10.0+cpu` |
| `transformers` | `5.12.1` |
| `keras` | `3.16.0` |
| `tensorflow` | `NOT INSTALLED` |
| `h5py` | `3.16.0` |
| `plotly` | `7.2.0` |
| `catboost` | `1.2.10` |

## Key Compatibility Findings
1. **LSTM Keras Backend**: `keras 3.16.0` loads `lstm_model.keras` cleanly using the existing `PyTorch` backend (`KERAS_BACKEND=torch`) without requiring full TensorFlow.
2. **scikit-learn Artifact Version**: `lstm_preprocessor.joblib` was pickled under `scikit-learn 1.6.1`, while this local environment has `1.9.0`. `src/model_loader.py` tries native `joblib.load` first and falls back cleanly to `_ExactLSTMPreprocessor` initialized with exact extracted parameters (`median=16.0`, `mean=16.009527777777777`, `scale=1.4144662516321034`, identical OneHotEncoder category order).
3. **Production Deployment**: `requirements.txt` pins `scikit-learn==1.6.1` for native unpickling on Streamlit Community Cloud, plus `keras>=3.5.0` and `h5py>=3.10.0`.
