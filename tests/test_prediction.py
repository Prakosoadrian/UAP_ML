"""Unit tests for evaluation metrics loading and prediction validation."""

from __future__ import annotations

import unittest

from src.config import CLASS_NAMES, ID2LABEL
from src.evaluation import (
    generate_honest_comparison_insights,
    load_metrics_json,
    load_model_comparison_df,
)
from src.model_loader import ModelBundle
from src.prediction import run_prediction
from src.preprocessing import validate_scenario_c_input


class TestEvaluationAndPrediction(unittest.TestCase):
    def test_label_mapping_matches_artifacts(self) -> None:
        self.assertEqual(CLASS_NAMES, ["Rendah", "Sedang", "Tinggi"])
        self.assertEqual(ID2LABEL[0], "Rendah")
        self.assertEqual(ID2LABEL[1], "Sedang")
        self.assertEqual(ID2LABEL[2], "Tinggi")

    def test_metrics_files_load(self) -> None:
        df = load_model_comparison_df()
        metrics = load_metrics_json()
        self.assertFalse(df.empty)
        self.assertIn("LSTM", df["model"].values)
        self.assertIn("BERT", df["model"].values)
        self.assertIn("best_model_by_macro_f1", metrics)
        insights = generate_honest_comparison_insights(df)
        self.assertGreaterEqual(len(insights), 2)

    def test_unavailable_bundle_raises_runtime_error(self) -> None:
        bundle = ModelBundle(name="LSTM", available=False, error_message="Missing Keras")
        sample = {
            "Student Age": 16,
            "Student year": "Year 10",
            "Father Degree": "Bachelor",
            "Mother Degree": "Master",
            "Education Type": "IB",
        }
        with self.assertRaises(RuntimeError):
            run_prediction(sample, bundle)

    def test_scenario_c_validation_accepts_unknown_and_subjects(self) -> None:
        sample = {
            "Student Age": 16,
            "Student year": "Year 10",
            "Father Degree": "Unknown",
            "Mother Degree": "Master",
            "Education Type": "IB",
            **{f"Subject_{i}": 80.0 for i in range(1, 11)},
        }
        ok, errors, cleaned = validate_scenario_c_input(sample)
        self.assertTrue(ok)
        self.assertEqual(errors, [])
        self.assertEqual(cleaned["Father Degree"], "Unknown")
        self.assertEqual(cleaned["Subject_10"], 80.0)

    def test_scenario_c_validation_rejects_out_of_range_score(self) -> None:
        sample = {
            "Student Age": 16,
            "Student year": "Year 10",
            "Father Degree": "Bachelor",
            "Mother Degree": "Master",
            "Education Type": "IB",
            **{f"Subject_{i}": 150.0 if i == 3 else 75.0 for i in range(1, 11)},
        }
        ok, errors, _ = validate_scenario_c_input(sample)
        self.assertFalse(ok)
        self.assertTrue(any("Subject_3" in e for e in errors))


if __name__ == "__main__":
    unittest.main()
