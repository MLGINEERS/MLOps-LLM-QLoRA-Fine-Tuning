import importlib.util
import json
from pathlib import Path
from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from llmFineTuner import logger


def get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def bitsandbytes_available() -> bool:
    return torch.cuda.is_available() and importlib.util.find_spec("bitsandbytes") is not None


def resolve_method(method: str) -> str:
    method = method.lower()
    if method not in {"qlora", "lora"}:
        raise ValueError(f"Unsupported fine-tuning method: {method}")
    if method == "qlora" and not bitsandbytes_available():
        logger.warning("QLoRA requires CUDA and bitsandbytes, falling back to LoRA")
        return "lora"
    return method


def compute_dtype() -> torch.dtype:
    return torch.float16 if torch.cuda.is_available() else torch.float32


def load_tokenizer(model_name_or_path: str, padding_side: str = "right"):
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = padding_side
    return tokenizer


def load_base_model(model_name: str, method: str = "lora", for_training: bool = False):
    method = resolve_method(method)
    kwargs = {}
    if method == "qlora":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype(),
        )
        kwargs["device_map"] = {"": 0}
        kwargs["dtype"] = compute_dtype()
    else:
        kwargs["dtype"] = torch.float32 if for_training else compute_dtype()

    logger.info(f"Loading base model {model_name} ({method}, training={for_training})")
    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    if method != "qlora":
        model.to(get_device())
    model.config.use_cache = not for_training
    return model


def read_adapter_base_model(adapter_dir: Path) -> Optional[str]:
    config_file = Path(adapter_dir) / "adapter_config.json"
    if not config_file.exists():
        return None
    with open(config_file, encoding="utf-8") as f:
        return json.load(f).get("base_model_name_or_path")


def adapter_exists(adapter_dir: Path) -> bool:
    adapter_dir = Path(adapter_dir)
    return (adapter_dir / "adapter_config.json").exists() and any(adapter_dir.glob("adapter_model.*"))
