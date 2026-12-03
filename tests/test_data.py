import math

from llmFineTuner.components.data_ingestion import to_text
from llmFineTuner.components.data_validation import DataValidation


def test_to_text_converts_mixed_answer_types():
    assert to_text([0.659, 0.242]) == "[0.659, 0.242]"
    assert to_text(10) == "10"
    assert to_text(None) is None
    assert to_text(math.nan) is None


def test_total_variation_distance():
    assert DataValidation._total_variation({"a": 0.5, "b": 0.5}, {"a": 0.5, "b": 0.5}) == 0.0
    assert DataValidation._total_variation({"a": 1.0}, {"b": 1.0}) == 1.0
