# Inference Pipeline Specification — EduPredict AI

## 1. Input Validation (`src/preprocessing.py`)
`validate_student_input(raw_input)` enforces:
- Required keys: `Student Age`, `Student year`, `Father Degree`, `Mother Degree`, `Education Type`
- `Student Age`: finite numeric in `[12, 22]`
- Categorical membership against exact training categories from `lstm_preprocessor.joblib`

## 2. BERT Inference Path
1. Serialize ordered DataFrame row:
   `"Student Age: {v} ; Student year: {v} ; Father Degree: {v} ; Mother Degree: {v} ; Education Type: {v}"`
2. Tokenize via `AutoTokenizer.from_pretrained(...)` with `max_length=128`, `truncation=True`, `padding=True`, `return_tensors="pt"`.
3. Forward pass under `torch.no_grad()` → `torch.softmax(logits, dim=-1)`.
4. Map indices via `ID2LABEL = {0: "Rendah", 1: "Sedang", 2: "Tinggi"}`.

## 3. LSTM Inference Path
1. Build single-row DataFrame ordered strictly by `FEATURE_COLUMNS`.
2. Transform via saved `lstm_preprocessor.joblib` (`SimpleImputer` + `StandardScaler` + `OneHotEncoder`).
   - If runtime `scikit-learn` cannot execute the `1.6.1` pickle, `_ExactLSTMPreprocessor` applies identical extracted parameters (`median=16.0`, `mean=16.009527777777777`, `scale=1.4144662516321034`, identical category order).
3. Reshape output array from `(batch, 16)` to **`(batch, 16, 1)`** (`float32`).
4. Run `model.predict(x, verbose=0)` using TensorFlow Keras or Keras 3 + PyTorch backend (`KERAS_BACKEND=torch`, with temp `KERAS_HOME` fallback if `~/.keras/keras.json` is unreadable).
5. Map `argmax` index via `ID2LABEL = {0: "Rendah", 1: "Sedang", 2: "Tinggi"}`.

## 4. Standardized Output (`PredictionResult`)
Contains: `model_name`, `predicted_id`, `predicted_label`, `probabilities`, `max_probability`, `serialized_input`, `raw_input`, and calibration disclaimer `note`.
