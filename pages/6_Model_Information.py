"""Model Information page documenting exact artifact metadata and limitations."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import (
    ARTIFACTS_DIR,
    BERT_MAX_LENGTH,
    DATA_SPLIT,
    FEATURE_COLUMNS,
    ID2LABEL,
    LSTM_FEATURES_PER_TIMESTEP,
    LSTM_TIMESTEPS,
    METADATA,
    RANDOM_SEED,
    SUBJECT_COLUMNS_TARGET_ONLY,
)
from src.evaluation import load_metrics_json
from src.ui import render_page_header

render_page_header(
    title="Model Information",
    subtitle=(
        "Technical specification, preprocessing design, training split, architecture details, "
        "and known limitations derived directly from saved artifact metadata."
    ),
    eyebrow="DOCUMENTATION",
)

metrics_json = load_metrics_json()

col1, col2 = st.columns(2)

with col1:
    st.markdown('<div class="ep-panel">', unsafe_allow_html=True)
    st.markdown('<div class="ep-panel-title">Dataset & Target Construction</div>', unsafe_allow_html=True)
    st.markdown(
        f"""
        - **Dataset**: `{METADATA.get('dataset', 'mohamedalabasy/education-in-egypt')}` (50,000 records)
        - **Target Column**: `{METADATA.get('target_column', 'academic_performance')}`
        - **Target Rule**: {METADATA.get('target_definition', 'Tertiles of mean subject scores')}
        - **Subject Columns Used for Target Only**: `{SUBJECT_COLUMNS_TARGET_ONLY[0]}` – `{SUBJECT_COLUMNS_TARGET_ONLY[-1]}`
        - **Label Mapping**: {", ".join([f"`{k} = {v}`" for k, v in ID2LABEL.items()])}
        - **Random Seed**: `{RANDOM_SEED}`
        """
    )
    st.markdown("</div>", unsafe_allow_html=True)

with col2:
    st.markdown('<div class="ep-panel">', unsafe_allow_html=True)
    st.markdown('<div class="ep-panel-title">Data Split Protocol</div>', unsafe_allow_html=True)
    split_df = pd.DataFrame(
        [{"Split": k, "Percentage": f"{v}%"} for k, v in DATA_SPLIT.items()]
    )
    st.dataframe(split_df, use_container_width=True, hide_index=True)
    st.caption(
        f"Active artifacts directory resolved dynamically: `{ARTIFACTS_DIR.name}`"
    )
    st.markdown("</div>", unsafe_allow_html=True)

st.markdown("#### Model Architectures")
a1, a2 = st.columns(2)

with a1:
    st.markdown('<div class="ep-panel">', unsafe_allow_html=True)
    st.markdown('<div class="ep-panel-title">BERT (Primary Runtime Model)</div>', unsafe_allow_html=True)
    st.markdown(
        f"""
        - **Checkpoint**: `{METADATA.get('bert_checkpoint', 'bert-base-uncased')}`
        - **Architecture**: `BertForSequenceClassification` (12 layers, 768 hidden, 12 heads)
        - **Weights Format**: `model.safetensors` (~417.67 MB)
        - **Max Sequence Length**: `{BERT_MAX_LENGTH}`
        - **Text Serialization**: `{METADATA.get('text_serialization', 'column_name: value ; ...')}`
        - **Example Input**: `Student Age: 16 ; Student year: Year 10 ; Father Degree: Bachelor ; Mother Degree: Master ; Education Type: IB`
        """
    )
    st.markdown("</div>", unsafe_allow_html=True)

with a2:
    st.markdown('<div class="ep-panel">', unsafe_allow_html=True)
    st.markdown('<div class="ep-panel-title">LSTM (Secondary Artifact)</div>', unsafe_allow_html=True)
    st.markdown(
        f"""
        - **Framework**: Keras 3.15.1 `Sequential` (`lstm_model.keras`, ~0.39 MB)
        - **Input Shape**: `(batch, {LSTM_TIMESTEPS}, {LSTM_FEATURES_PER_TIMESTEP})`
        - **Layers**: `LSTM(64, return_sequences=True)` → `Dropout(0.3)` → `LSTM(32)` → `Dropout(0.25)` → `Dense(32, relu)` → `Dropout(0.2)` → `Dense(3, softmax)`
        - **Preprocessor**: `scikit-learn 1.6.1` `ColumnTransformer` (`SimpleImputer` + `StandardScaler` + `OneHotEncoder`)
        - **Features Used**: {", ".join([f"`{f}`" for f in FEATURE_COLUMNS])}
        """
    )
    st.markdown("</div>", unsafe_allow_html=True)

st.markdown("#### Modeling Limitations")
st.markdown(
    """
    1. **Tabular-as-Sequence (LSTM):** The LSTM treats 16 one-hot and scaled tabular features as a synthetic sequence of timesteps rather than genuine temporal observations.
    2. **Tabular-as-Text (BERT):** BERT encodes short structured key–value strings (`column: value ; ...`), which adds substantial compute overhead without domain-specific pretraining on tabular education records.
    3. **Feature Signal Ceiling:** Excluding all 10 subject scores forces both models to rely exclusively on 5 demographic/background features, producing test scores near the 33.33% 3-class random baseline.
    4. **Uncalibrated Scores:** Softmax outputs are not post-hoc temperature- or Platt-calibrated and should not be interpreted as exact real-world probabilities.
    5. **Compatibility Pin:** `lstm_preprocessor.joblib` requires `scikit-learn==1.6.1` plus TensorFlow/Keras to load cleanly without unverified pickle shims.
    """
)

with st.expander("Raw metrics.json Snapshot"):
    st.json(metrics_json)
