from llmFineTuner.config.configuration import ConfigurationManager
from llmFineTuner.utils.prompting import build_messages, build_system_prompt, normalize_choice, normalize_text


def test_normalize_text_collapses_whitespace():
    assert normalize_text("  What   is\n a  tensor? ") == "What is a tensor?"
    assert normalize_text(None) == ""


def test_normalize_choice_is_case_insensitive_with_default():
    levels = ["Beginner", "Expert"]
    assert normalize_choice("expert", levels, "Beginner") == "Expert"
    assert normalize_choice("exploration policies", levels, "Beginner") == "Beginner"
    assert normalize_choice(None, levels, "Beginner") == "Beginner"


def test_build_messages_contains_level_and_style():
    messages = build_messages("What is SGD?", "You are a tutor.", "Beginner", "Answer in one short sentence.", "Stochastic gradient descent.")
    assert [m["role"] for m in messages] == ["system", "user", "assistant"]
    assert "Beginner audience" in messages[0]["content"]
    assert messages[0]["content"].endswith("Answer in one short sentence.")
    assert messages[2]["content"] == "Stochastic gradient descent."


def test_build_system_prompt_without_options():
    assert build_system_prompt("You are a tutor.") == "You are a tutor."


def test_prompt_config_style_instruction_fallback():
    prompt = ConfigurationManager().get_prompt_config()
    assert prompt.style_instruction("concise") == prompt.style_instructions["concise"]
    assert prompt.style_instruction("unknown") == prompt.style_instructions[prompt.default_style]
    assert prompt.default_level in prompt.levels
