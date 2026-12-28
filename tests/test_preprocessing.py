"""Unit tests for input validation and BERT text serialization."""

from __future__ import annotations

import unittest

from src.config import FEATURE_COLUMNS
from src.preprocessing import (
    build_input_dataframe,
    serialize_to_bert_text,
    validate_student_input,
)


class TestPreprocessing(unittest.TestCase):
    def setUp(self) -> None:
        self.valid_input = {
            "Student Age": 16,
            "Student year": "Year 10",
            "Father Degree": "Bachelor",
            "Mother Degree": "Master",
            "Education Type": "IB",
        }

    def test_valid_input_passes(self) -> None:
        ok, errors, cleaned = validate_student_input(self.valid_input)
        self.assertTrue(ok)
        self.assertEqual(errors, [])
        self.assertEqual(cleaned["Student Age"], 16)
        self.assertEqual(cleaned["Education Type"], "IB")

    def test_missing_field_rejected(self) -> None:
        bad = dict(self.valid_input)
        del bad["Mother Degree"]
        ok, errors, _ = validate_student_input(bad)
        self.assertFalse(ok)
        self.assertTrue(any("Mother Degree" in e for e in errors))

    def test_out_of_range_age_rejected(self) -> None:
        bad = dict(self.valid_input, **{"Student Age": 50})
        ok, errors, _ = validate_student_input(bad)
        self.assertFalse(ok)
        self.assertTrue(any("Student Age" in e for e in errors))

    def test_invalid_category_rejected(self) -> None:
        bad = dict(self.valid_input, **{"Education Type": "UnknownTrack"})
        ok, errors, _ = validate_student_input(bad)
        self.assertFalse(ok)
        self.assertTrue(any("Education Type" in e for e in errors))

    def test_dataframe_column_order(self) -> None:
        _, _, cleaned = validate_student_input(self.valid_input)
        df = build_input_dataframe(cleaned)
        self.assertEqual(list(df.columns), FEATURE_COLUMNS)
        self.assertEqual(len(df), 1)

    def test_bert_serialization_format(self) -> None:
        _, _, cleaned = validate_student_input(self.valid_input)
        text = serialize_to_bert_text(cleaned)
        self.assertEqual(
            text,
            "Student Age: 16 ; Student year: Year 10 ; Father Degree: Bachelor ; "
            "Mother Degree: Master ; Education Type: IB",
        )


if __name__ == "__main__":
    unittest.main()
