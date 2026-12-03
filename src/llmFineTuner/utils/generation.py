from typing import Optional, Sequence

import torch

from llmFineTuner.entity.config_entity import PromptConfig
from llmFineTuner.utils.prompting import build_messages


def render_prompt(tokenizer, prompt: PromptConfig, question: str, level: Optional[str], style: Optional[str], answer: Optional[str] = None) -> str:
    return tokenizer.apply_chat_template(
        build_messages(question, prompt.system_prompt, level, prompt.style_instruction(style), answer),
        tokenize=False,
        add_generation_prompt=answer is None,
    )


@torch.inference_mode()
def generate_answers(
    model,
    tokenizer,
    prompt: PromptConfig,
    questions: Sequence[str],
    levels: Sequence[Optional[str]],
    styles: Sequence[Optional[str]],
    max_new_tokens: int = 256,
    temperature: float = 0.0,
    top_p: float = 1.0,
    repetition_penalty: float = 1.0,
    batch_size: int = 8,
) -> list[str]:
    previous_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    generation_kwargs = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tokenizer.pad_token_id,
        "repetition_penalty": repetition_penalty,
    }
    if temperature > 0:
        generation_kwargs.update(do_sample=True, temperature=temperature, top_p=top_p, top_k=None)
    else:
        generation_kwargs.update(do_sample=False, temperature=None, top_p=None, top_k=None)

    answers = []
    try:
        for start in range(0, len(questions), batch_size):
            end = start + batch_size
            prompts = [
                render_prompt(tokenizer, prompt, question, level, style)
                for question, level, style in zip(questions[start:end], levels[start:end], styles[start:end])
            ]
            encoded = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            output = model.generate(**encoded, **generation_kwargs)
            new_tokens = output[:, encoded["input_ids"].shape[1]:]
            answers.extend(text.strip() for text in tokenizer.batch_decode(new_tokens, skip_special_tokens=True))
    finally:
        tokenizer.padding_side = previous_padding_side
    return answers
