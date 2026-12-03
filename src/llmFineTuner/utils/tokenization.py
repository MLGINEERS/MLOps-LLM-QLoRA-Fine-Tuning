from llmFineTuner.entity.config_entity import PromptConfig
from llmFineTuner.utils.generation import render_prompt

IGNORE_INDEX = -100


def tokenize_supervised_example(tokenizer, prompt: PromptConfig, record: dict, max_seq_length: int) -> dict:
    prompt_text = render_prompt(tokenizer, prompt, record["question"], record.get("level"), record.get("style"))
    full_text = render_prompt(tokenizer, prompt, record["question"], record.get("level"), record.get("style"), record["answer"])
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    input_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"][:max_seq_length]
    labels = ([IGNORE_INDEX] * len(prompt_ids) + input_ids[len(prompt_ids):])[:len(input_ids)]
    return {"input_ids": input_ids, "attention_mask": [1] * len(input_ids), "labels": labels}


def count_tokens(tokenizer, prompt: PromptConfig, record: dict) -> int:
    full_text = render_prompt(tokenizer, prompt, record["question"], record.get("level"), record.get("style"), record["answer"])
    return len(tokenizer(full_text, add_special_tokens=False)["input_ids"])
