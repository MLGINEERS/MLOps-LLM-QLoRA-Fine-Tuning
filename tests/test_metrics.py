import pytest

from llmFineTuner.utils.metrics import text_generation_scores, token_f1


def test_token_f1_identical_and_disjoint():
    assert token_f1("gradient descent", "Gradient descent") == 1.0
    assert token_f1("cats", "dogs") == 0.0


def test_text_generation_scores_ranges():
    scores = text_generation_scores(
        ["Dropout randomly disables neurons during training."],
        ["Dropout randomly drops neurons during training to reduce overfitting."],
    )
    assert set(scores) == {"rouge1", "rouge2", "rougeL", "token_f1"}
    assert all(0.0 < value <= 1.0 for value in scores.values())


def test_text_generation_scores_validates_input():
    with pytest.raises(ValueError):
        text_generation_scores(["a"], [])
