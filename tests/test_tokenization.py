import pytest

from llmFineTuner.config.configuration import ConfigurationManager
from llmFineTuner.utils.tokenization import IGNORE_INDEX, count_tokens, tokenize_supervised_example


@pytest.fixture(scope="module")
def tokenizer_and_prompt():
    from llmFineTuner.utils.modeling import load_tokenizer

    config = ConfigurationManager()
    params = config.params
    try:
        tokenizer = load_tokenizer(params.BASE_MODEL)
    except Exception as e:
        pytest.skip(f"Tokenizer not available: {e}")
    return tokenizer, config.get_prompt_config()


def test_only_answer_tokens_are_trained(tokenizer_and_prompt):
    tokenizer, prompt = tokenizer_and_prompt
    record = {"question": "What is a tensor?", "answer": "A tensor is a multi-dimensional array.", "level": "Beginner", "style": "concise"}
    example = tokenize_supervised_example(tokenizer, prompt, record, max_seq_length=512)
    assert len(example["input_ids"]) == len(example["labels"]) == count_tokens(tokenizer, prompt, record)
    trained = [token for token, label in zip(example["input_ids"], example["labels"]) if label != IGNORE_INDEX]
    assert "A tensor is a multi-dimensional array." in tokenizer.decode(trained)
    assert "What is a tensor?" not in tokenizer.decode(trained)


def test_truncation(tokenizer_and_prompt):
    tokenizer, prompt = tokenizer_and_prompt
    record = {"question": "What is a tensor?", "answer": "word " * 400, "level": "Expert", "style": "brief"}
    example = tokenize_supervised_example(tokenizer, prompt, record, max_seq_length=64)
    assert len(example["input_ids"]) == 64
