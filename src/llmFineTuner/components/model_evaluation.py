import gc
import math
import random
import shutil
from typing import Optional

import torch
from peft import PeftModel
from transformers import DataCollatorForSeq2Seq

from llmFineTuner import logger
from llmFineTuner.cloud_storage.s3_storage import S3Storage
from llmFineTuner.entity.config_entity import ModelEvaluationConfig
from llmFineTuner.utils.common import read_jsonl, write_jsonl, save_json
from llmFineTuner.utils.generation import generate_answers
from llmFineTuner.utils.metrics import text_generation_scores
from llmFineTuner.utils.modeling import adapter_exists, load_base_model, load_tokenizer, read_adapter_base_model
from llmFineTuner.utils.tokenization import IGNORE_INDEX, tokenize_supervised_example

SELECTION_METRIC = "rougeL"


class ModelEvaluation:
    def __init__(self, config: ModelEvaluationConfig):
        self.config = config
        self.rng = random.Random(self.config.seed)

    def _sample(self, records: list, limit: Optional[int]) -> list:
        if limit and len(records) > limit:
            return self.rng.sample(records, limit)
        return records

    def fetch_production_adapter(self):
        target = self.config.production_adapter_dir
        if target.exists():
            shutil.rmtree(target)

        if self.config.bucket_name:
            storage = S3Storage(self.config.bucket_name)
            if storage.is_available() and storage.prefix_exists(self.config.s3_model_prefix):
                storage.download_directory(self.config.s3_model_prefix, target)
                logger.info("Production adapter downloaded from S3")
        elif adapter_exists(self.config.serving_model_dir):
            shutil.copytree(self.config.serving_model_dir, target)
            logger.info(f"Production adapter copied from {self.config.serving_model_dir}")

        if not adapter_exists(target):
            logger.info("No production adapter found, the fine-tuned model is compared with the base model")
            return None
        if read_adapter_base_model(target) != self.config.base_model:
            logger.warning("Production adapter was trained on a different base model, skipping the comparison")
            return None
        return target

    @torch.inference_mode()
    def compute_loss(self, model, tokenizer, records: list) -> float:
        collator = DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=IGNORE_INDEX)
        features = [tokenize_supervised_example(tokenizer, self.config.prompt, r, self.config.max_seq_length) for r in records]
        features.sort(key=lambda f: len(f["input_ids"]))
        total_loss, total_tokens = 0.0, 0
        for start in range(0, len(features), self.config.batch_size):
            batch = collator(features[start:start + self.config.batch_size])
            batch = {k: v.to(model.device) for k, v in batch.items()}
            loss = model(**batch).loss.float().item()
            tokens = int((batch["labels"][:, 1:] != IGNORE_INDEX).sum().item())
            total_loss += loss * tokens
            total_tokens += tokens
        return total_loss / max(total_tokens, 1)

    def _score_model(self, name: str, model, tokenizer, loss_records: list, generation_records: list) -> dict:
        logger.info(f"Evaluating {name} model")
        loss = self.compute_loss(model, tokenizer, loss_records)
        answers = generate_answers(
            model,
            tokenizer,
            self.config.prompt,
            questions=[r["question"] for r in generation_records],
            levels=[r["level"] for r in generation_records],
            styles=[r["style"] for r in generation_records],
            max_new_tokens=self.config.max_new_tokens,
            temperature=0.0,
            batch_size=self.config.batch_size,
        )
        scores = text_generation_scores(answers, [r["answer"] for r in generation_records])
        scores["loss"] = round(loss, 4)
        scores["perplexity"] = round(math.exp(loss), 4)
        scores["mean_answer_words"] = round(sum(len(a.split()) for a in answers) / len(answers), 2)
        logger.info(f"{name}: {scores}")
        self.answers[name] = answers
        return scores

    def evaluate(self):
        records = read_jsonl(self.config.test_data_file)
        loss_records = self._sample(records, self.config.max_eval_samples)
        generation_records = self._sample(records, self.config.num_generation_samples)
        production_dir = self.fetch_production_adapter()

        tokenizer = load_tokenizer(str(self.config.adapter_dir))
        base_model = load_base_model(self.config.base_model, "lora", for_training=False)
        model = PeftModel.from_pretrained(base_model, str(self.config.adapter_dir), adapter_name="fine_tuned")
        if production_dir is not None:
            model.load_adapter(str(production_dir), adapter_name="production")
        model.eval()

        self.answers = {}
        results = {}
        with model.disable_adapter():
            results["base"] = self._score_model("base", model, tokenizer, loss_records, generation_records)
        model.set_adapter("fine_tuned")
        results["fine_tuned"] = self._score_model("fine_tuned", model, tokenizer, loss_records, generation_records)
        if production_dir is not None:
            model.set_adapter("production")
            results["production"] = self._score_model("production", model, tokenizer, loss_records, generation_records)

        reference = "production" if "production" in results else "base"
        improvement = results["fine_tuned"][SELECTION_METRIC] - results[reference][SELECTION_METRIC]
        is_model_accepted = improvement > self.config.change_threshold

        report = {
            "selection_metric": SELECTION_METRIC,
            "reference_model": reference,
            "improvement": round(improvement, 4),
            "change_threshold": self.config.change_threshold,
            "is_model_accepted": is_model_accepted,
            "num_loss_samples": len(loss_records),
            "num_generation_samples": len(generation_records),
            "models": results,
        }
        save_json(self.config.report_file, report)

        scores = {f"{name}_{metric}": value for name, metrics in results.items() for metric, value in metrics.items()}
        scores["is_model_accepted"] = int(is_model_accepted)
        save_json(self.config.scores_file, scores)

        predictions = []
        for i, record in enumerate(generation_records):
            row = {k: record[k] for k in ("question", "level", "style", "topic")}
            row["reference"] = record["answer"]
            row.update({name: answers[i] for name, answers in self.answers.items()})
            predictions.append(row)
        write_jsonl(self.config.predictions_file, predictions)

        logger.info(f"Model accepted: {is_model_accepted} ({SELECTION_METRIC} improvement over {reference}: {improvement:.4f})")
        del model, base_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return report
