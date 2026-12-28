"""Cached model loading for BERT (primary) and LSTM (optional/secondary)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.config import (
    BERT_MODEL_DIR,
    HF_BERT_REPO_ID,
    LSTM_MODEL_PATH,
    LSTM_PREPROCESSOR_PATH,
    SCENARIO_C_MODEL_PATH,
    SCENARIO_C_PREPROCESSOR_PATH,
    SCENARIO_C_THRESHOLDS_PATH,
    load_json_file,
)

logger = logging.getLogger(__name__)


@dataclass
class ModelBundle:
    """Container for a loaded model and its runtime status."""

    name: str
    available: bool
    model: Any = None
    tokenizer: Any = None
    preprocessor: Any = None
    source: str = ""
    error_message: str = ""


def _get_bert_source() -> tuple[str | Path | None, str]:
    """Return local BERT directory if present, otherwise HF Hub repo ID if configured."""
    if BERT_MODEL_DIR.exists() and (BERT_MODEL_DIR / "config.json").exists():
        weights_exist = (BERT_MODEL_DIR / "model.safetensors").exists() or (
            BERT_MODEL_DIR / "pytorch_model.bin"
        ).exists()
        if weights_exist:
            return BERT_MODEL_DIR, "local"
    if HF_BERT_REPO_ID:
        return HF_BERT_REPO_ID, "huggingface_hub"
    return None, ""


def _load_bert_uncached() -> ModelBundle:
    """Load BERT tokenizer and sequence classification model into eval mode."""
    source, origin = _get_bert_source()
    if source is None:
        return ModelBundle(
            name="BERT",
            available=False,
            error_message=(
                "BERT weights were not found locally in bert_model/ and "
                "EDUPREDICT_HF_BERT_REPO is not configured."
            ),
        )
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(source))
        model = AutoModelForSequenceClassification.from_pretrained(str(source))
        model.eval()
        torch.set_grad_enabled(False)
        return ModelBundle(
            name="BERT",
            available=True,
            model=model,
            tokenizer=tokenizer,
            source=origin,
        )
    except Exception as exc:  # pragma: no cover - defensive runtime guard
        logger.exception("Failed to load BERT model")
        return ModelBundle(
            name="BERT",
            available=False,
            source=origin,
            error_message=f"Could not initialize BERT model: {exc}",
        )


class _ExactLSTMPreprocessor:
    """Version-independent preprocessor matching the exact parameters extracted from
    `lstm_preprocessor.joblib` (trained with scikit-learn 1.6.1).

    Used only when the runtime scikit-learn version cannot unpickle/transform
    the 1.6.1 pickle directly (e.g. scikit-learn 1.9.x removing `_RemainderColsList`
    and renaming `SimpleImputer._fit_dtype` to `_fill_dtype`).
    """

    NUM_MEDIAN: float = 16.0
    NUM_MEAN: float = 16.009527777777777
    NUM_SCALE: float = 1.4144662516321034
    CAT_DEFAULTS: dict[str, str] = {
        "Student year": "Year 10",
        "Father Degree": "Bachelor",
        "Mother Degree": "Master",
        "Education Type": "IB",
    }
    CAT_CATEGORIES: list[tuple[str, list[str]]] = [
        ("Student year", ["Year 10", "Year 11", "Year 12", "Year 9"]),
        ("Father Degree", ["Bachelor", "High School", "Master", "PhD"]),
        ("Mother Degree", ["Bachelor", "High School", "Master", "PhD"]),
        ("Education Type", ["IB", "IGCSE", "Thanweya"]),
    ]

    def transform(self, df: Any) -> Any:
        import numpy as np

        rows = []
        for _, row in df.iterrows():
            raw_age = row.get("Student Age", self.NUM_MEDIAN)
            try:
                age = float(raw_age)
                if np.isnan(age):
                    age = self.NUM_MEDIAN
            except (TypeError, ValueError):
                age = self.NUM_MEDIAN

            vec = [(age - self.NUM_MEAN) / self.NUM_SCALE]
            for col, cats in self.CAT_CATEGORIES:
                val = row.get(col, self.CAT_DEFAULTS[col])
                if val is None or (isinstance(val, float) and np.isnan(val)):
                    val = self.CAT_DEFAULTS[col]
                val_str = str(val)
                for cat in cats:
                    vec.append(1.0 if val_str == cat else 0.0)
            rows.append(vec)
        return np.asarray(rows, dtype=np.float32)


def _load_lstm_uncached() -> ModelBundle:
    """Load Keras LSTM model (using PyTorch backend when TensorFlow is absent)
    and fitted scikit-learn ColumnTransformer.
    """
    import os

    if not LSTM_MODEL_PATH.exists() or not LSTM_PREPROCESSOR_PATH.exists():
        return ModelBundle(
            name="LSTM",
            available=False,
            error_message="LSTM model or preprocessor artifact file is missing.",
        )

    preprocessor: Any = None
    pre_source = "joblib"
    try:
        import joblib
        import pandas as pd

        candidate = joblib.load(LSTM_PREPROCESSOR_PATH)
        # Verify transform works under the current scikit-learn version
        probe = pd.DataFrame(
            [
                {
                    "Student Age": 16,
                    "Student year": "Year 10",
                    "Father Degree": "Bachelor",
                    "Mother Degree": "Master",
                    "Education Type": "IB",
                }
            ]
        )
        _ = candidate.transform(probe)
        preprocessor = candidate
    except Exception as exc:
        logger.warning(
            "Falling back to _ExactLSTMPreprocessor because lstm_preprocessor.joblib "
            "could not run under current scikit-learn: %s",
            exc,
        )
        preprocessor = _ExactLSTMPreprocessor()
        pre_source = "exact_params_fallback"

    # Prefer TensorFlow Keras if installed; otherwise use Keras 3 with PyTorch backend
    keras_mod: Any = None
    backend_label = ""
    try:
        from tensorflow import keras as tf_keras  # type: ignore

        keras_mod = tf_keras
        backend_label = "tensorflow"
    except ImportError:
        try:
            import tempfile

            os.environ.setdefault("KERAS_BACKEND", "torch")
            default_keras_dir = Path.home() / ".keras"
            if not os.environ.get("KERAS_HOME"):
                try:
                    test_cfg = default_keras_dir / "keras.json"
                    if test_cfg.exists():
                        with test_cfg.open("r", encoding="utf-8"):
                            pass
                except PermissionError:
                    os.environ["KERAS_HOME"] = str(Path(tempfile.gettempdir()) / "edupredict_keras")
            import keras as standalone_keras  # type: ignore

            keras_mod = standalone_keras
            backend_label = str(standalone_keras.backend.backend())
        except ImportError:
            return ModelBundle(
                name="LSTM",
                available=False,
                error_message=(
                    "TensorFlow/Keras is not installed in this environment. "
                    "Install keras>=3.5.0 (with PyTorch already installed) or tensorflow>=2.18.0."
                ),
            )

    try:
        model = keras_mod.models.load_model(LSTM_MODEL_PATH, compile=False)
        return ModelBundle(
            name="LSTM",
            available=True,
            model=model,
            preprocessor=preprocessor,
            source=f"local ({backend_label}, {pre_source})",
        )
    except Exception as exc:  # pragma: no cover - defensive runtime guard
        logger.exception("Failed to load LSTM model")
        return ModelBundle(
            name="LSTM",
            available=False,
            error_message=f"Could not initialize LSTM model: {exc}",
        )


def _load_lstm_scenario_c_uncached() -> ModelBundle:
    """Load Phase 10 Scenario C Optimized LSTM (Academic Classification / target-derived)."""
    import os
    import tempfile

    if (
        not SCENARIO_C_MODEL_PATH.exists()
        or not SCENARIO_C_PREPROCESSOR_PATH.exists()
        or not SCENARIO_C_THRESHOLDS_PATH.exists()
    ):
        return ModelBundle(
            name="LSTM_Scenario_C",
            available=False,
            error_message="Phase 10 Scenario C LSTM artifact files are missing.",
        )

    try:
        import joblib

        preprocessor = joblib.load(SCENARIO_C_PREPROCESSOR_PATH)
        thresholds_cfg = load_json_file(SCENARIO_C_THRESHOLDS_PATH)
    except Exception as exc:
        return ModelBundle(
            name="LSTM_Scenario_C",
            available=False,
            error_message=f"Could not load Scenario C preprocessor or thresholds: {exc}",
        )

    keras_mod: Any = None
    backend_label = ""
    try:
        from tensorflow import keras as tf_keras  # type: ignore

        keras_mod = tf_keras
        backend_label = "tensorflow"
    except ImportError:
        try:
            os.environ.setdefault("KERAS_BACKEND", "torch")
            default_keras_dir = Path.home() / ".keras"
            if not os.environ.get("KERAS_HOME"):
                try:
                    test_cfg = default_keras_dir / "keras.json"
                    if test_cfg.exists():
                        with test_cfg.open("r", encoding="utf-8"):
                            pass
                except PermissionError:
                    os.environ["KERAS_HOME"] = str(Path(tempfile.gettempdir()) / "edupredict_keras")
            import keras as standalone_keras  # type: ignore

            keras_mod = standalone_keras
            backend_label = str(standalone_keras.backend.backend())
        except ImportError:
            return ModelBundle(
                name="LSTM_Scenario_C",
                available=False,
                error_message="TensorFlow/Keras is not installed in this environment.",
            )

    try:
        model = keras_mod.models.load_model(SCENARIO_C_MODEL_PATH, compile=False)
        return ModelBundle(
            name="LSTM_Scenario_C",
            available=True,
            model=model,
            preprocessor={"transformer": preprocessor, "thresholds": thresholds_cfg},
            source=f"phase10_scenario_C ({backend_label})",
        )
    except Exception as exc:  # pragma: no cover - defensive runtime guard
        logger.exception("Failed to load Phase 10 Scenario C LSTM")
        return ModelBundle(
            name="LSTM_Scenario_C",
            available=False,
            error_message=f"Could not initialize Scenario C LSTM: {exc}",
        )


def _make_cached_loaders():
    """Wrap loaders in st.cache_resource when running inside Streamlit."""
    try:
        import streamlit as st

        @st.cache_resource(show_spinner="Loading BERT model...")
        def load_bert_model() -> ModelBundle:
            return _load_bert_uncached()

        @st.cache_resource(show_spinner="Loading LSTM model...")
        def load_lstm_model() -> ModelBundle:
            return _load_lstm_uncached()

        @st.cache_resource(show_spinner="Loading LSTM Scenario C model...")
        def load_lstm_scenario_c_model() -> ModelBundle:
            return _load_lstm_scenario_c_uncached()

        return load_bert_model, load_lstm_model, load_lstm_scenario_c_model
    except Exception:
        return _load_bert_uncached, _load_lstm_uncached, _load_lstm_scenario_c_uncached


load_bert_model, load_lstm_model, load_lstm_scenario_c_model = _make_cached_loaders()


def get_available_models() -> dict[str, ModelBundle]:
    """Return status bundles for original production models (BERT & LSTM)."""
    return {
        "BERT": load_bert_model(),
        "LSTM": load_lstm_model(),
    }


def get_model_status_summary() -> dict[str, dict[str, Any]]:
    """Return lightweight availability metadata suitable for sidebar status badges."""
    bundles = {
        **get_available_models(),
        "LSTM (Scenario C)": load_lstm_scenario_c_model(),
    }
    summary: dict[str, dict[str, Any]] = {}
    for name, bundle in bundles.items():
        summary[name] = {
            "available": bundle.available,
            "source": bundle.source,
            "error_message": bundle.error_message,
        }
    return summary
