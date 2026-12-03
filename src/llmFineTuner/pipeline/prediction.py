import json
import shutil
import threading
import time
from pathlib import Path
from typing import Optional

from peft import PeftModel

from llmFineTuner import logger
from llmFineTuner.cloud_storage.s3_storage import S3Storage
from llmFineTuner.config.configuration import ConfigurationManager
from llmFineTuner.entity.config_entity import GenerationConfig
from llmFineTuner.utils.generation import generate_answers
from llmFineTuner.utils.modeling import adapter_exists, get_device, load_base_model, load_tokenizer, read_adapter_base_model
from llmFineTuner.utils.prompting import normalize_choice, normalize_text


class PredictionPipeline:
    def __init__(self, config: Optional[GenerationConfig] = None):
        self.config = config or ConfigurationManager().get_generation_config()
        self.lock = threading.Lock()
        self.model = None
        self.tokenizer = None
        self.adapter_dir = None
        self.adapter_source = None
        self.base_model = self.config.base_model
        self.model_card = {}

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    def sync_from_s3(self) -> bool:
        if not self.config.bucket_name:
            return False
        storage = S3Storage(self.config.bucket_name)
        if not storage.is_available() or not storage.prefix_exists(self.config.s3_model_prefix):
            return False
        download_dir = self.config.serving_model_dir.parent / "adapter_download"
        if download_dir.exists():
            shutil.rmtree(download_dir)
        storage.download_directory(self.config.s3_model_prefix, download_dir)
        if not adapter_exists(download_dir):
            return False
        if self.config.serving_model_dir.exists():
            shutil.rmtree(self.config.serving_model_dir)
        download_dir.rename(self.config.serving_model_dir)
        return True

    def resolve_adapter(self) -> Optional[Path]:
        if self.sync_from_s3():
            self.adapter_source = f"s3://{self.config.bucket_name}/{self.config.s3_model_prefix}"
            return self.config.serving_model_dir
        for candidate in (self.config.serving_model_dir, self.config.trained_adapter_dir):
            if adapter_exists(candidate):
                self.adapter_source = candidate.as_posix()
                return candidate
        self.adapter_source = None
        return None

    def load(self):
        self.adapter_dir = self.resolve_adapter()
        self.base_model = (read_adapter_base_model(self.adapter_dir) if self.adapter_dir else None) or self.config.base_model
        self.tokenizer = load_tokenizer(str(self.adapter_dir) if self.adapter_dir else self.base_model)
        model = load_base_model(self.base_model, "lora", for_training=False)
        if self.adapter_dir:
            model = PeftModel.from_pretrained(model, str(self.adapter_dir)).merge_and_unload()
            logger.info(f"Fine-tuned adapter loaded from {self.adapter_source}")
        else:
            logger.warning("No fine-tuned adapter found, serving the base model")
        model.eval()
        self.model = model

        card_file = Path(self.adapter_dir) / "model_card.json" if self.adapter_dir else None
        self.model_card = json.loads(card_file.read_text(encoding="utf-8")) if card_file and card_file.exists() else {}

    def unload(self):
        with self.lock:
            self.model = None
            self.tokenizer = None

    def info(self) -> dict:
        return {
            "loaded": self.is_loaded,
            "base_model": self.base_model,
            "fine_tuned": self.adapter_dir is not None,
            "adapter_source": self.adapter_source,
            "device": get_device(),
            "model_card": self.model_card,
        }

    def predict(
        self,
        question: str,
        level: Optional[str] = None,
        style: Optional[str] = None,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
    ) -> dict:
        question = normalize_text(question)
        if not question:
            raise ValueError("Question must not be empty")
        prompt = self.config.prompt
        level = normalize_choice(level, prompt.levels, prompt.default_level)
        style = normalize_choice(style, self.config.styles, prompt.default_style)

        with self.lock:
            if not self.is_loaded:
                self.load()
            start = time.perf_counter()
            answer = generate_answers(
                self.model,
                self.tokenizer,
                prompt,
                questions=[question],
                levels=[level],
                styles=[style],
                max_new_tokens=max_new_tokens or self.config.max_new_tokens,
                temperature=self.config.temperature if temperature is None else temperature,
                top_p=top_p or self.config.top_p,
                repetition_penalty=self.config.repetition_penalty,
                batch_size=1,
            )[0]
            latency = time.perf_counter() - start

        return {
            "question": question,
            "level": level,
            "style": style,
            "answer": answer,
            "latency_seconds": round(latency, 3),
            "model": {"base_model": self.base_model, "fine_tuned": self.adapter_dir is not None},
        }
