import re
from typing import Optional


def normalize_text(text: Optional[str]) -> str:
    if text is None:
        return ""
    return re.sub(r"\s+", " ", str(text)).strip()


def normalize_choice(value: Optional[str], choices: list[str], default: str) -> str:
    value = normalize_text(value).lower()
    for choice in choices:
        if choice.lower() == value:
            return choice
    return default


def build_system_prompt(system_prompt: str, level: Optional[str] = None, style_instruction: Optional[str] = None) -> str:
    parts = [system_prompt.strip()]
    level = normalize_text(level)
    if level:
        parts.append(f"Tailor the explanation to a {level} audience.")
    if style_instruction:
        parts.append(style_instruction.strip())
    return " ".join(parts)


def build_messages(
    question: str,
    system_prompt: str,
    level: Optional[str] = None,
    style_instruction: Optional[str] = None,
    answer: Optional[str] = None,
) -> list[dict[str, str]]:
    messages = [
        {"role": "system", "content": build_system_prompt(system_prompt, level, style_instruction)},
        {"role": "user", "content": normalize_text(question)},
    ]
    if answer is not None:
        messages.append({"role": "assistant", "content": normalize_text(answer)})
    return messages
