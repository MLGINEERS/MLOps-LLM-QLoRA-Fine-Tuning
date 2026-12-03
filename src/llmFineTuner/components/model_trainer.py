import gc
import math
import random

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import DataCollatorForSeq2Seq, Trainer, TrainingArguments, set_seed

from llmFineTuner import logger
from llmFineTuner.entity.config_entity import ModelTrainerConfig
from llmFineTuner.utils.common import read_jsonl, save_json, get_size
from llmFineTuner.utils.modeling import load_base_model, load_tokenizer, resolve_method
from llmFineTuner.utils.tokenization import IGNORE_INDEX, tokenize_supervised_example


class ModelTrainer:
    def __init__(self, config: ModelTrainerConfig):
        self.config = config
        self.method = resolve_method(self.config.method)
        set_seed(self.config.seed)

    def _load_records(self, path, limit):
        records = read_jsonl(path)
        if limit and len(records) > limit:
            records = random.Random(self.config.seed).sample(records, limit)
        return records

    def prepare_datasets(self):
        self.tokenizer = load_tokenizer(self.config.base_model, padding_side="right")
        train_records = self._load_records(self.config.train_data_file, self.config.max_train_samples)
        eval_records = self._load_records(self.config.test_data_file, self.config.max_eval_samples)

        def tokenize(record):
            return tokenize_supervised_example(self.tokenizer, self.config.prompt, record, self.config.max_seq_length)

        columns = list(train_records[0].keys())
        self.train_dataset = Dataset.from_list(train_records).map(tokenize, remove_columns=columns)
        self.eval_dataset = Dataset.from_list(eval_records).map(tokenize, remove_columns=columns)
        logger.info(f"Tokenized {len(self.train_dataset)} train and {len(self.eval_dataset)} eval examples")

    def prepare_model(self):
        model = load_base_model(self.config.base_model, self.method, for_training=True)
        if self.method == "qlora":
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=self.config.gradient_checkpointing)
        elif self.config.gradient_checkpointing:
            model.gradient_checkpointing_enable()
            model.enable_input_require_grads()

        lora_config = LoraConfig(
            r=self.config.lora_r,
            lora_alpha=self.config.lora_alpha,
            lora_dropout=self.config.lora_dropout,
            target_modules=self.config.target_modules,
            bias="none",
            task_type="CAUSAL_LM",
        )
        self.model = get_peft_model(model, lora_config)
        trainable, total = self.model.get_nb_trainable_parameters()
        logger.info(f"Trainable parameters: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")
        self.trainable_parameters = {"trainable": trainable, "total": total}

    def train(self):
        cuda = torch.cuda.is_available()
        args = TrainingArguments(
            output_dir=str(self.config.checkpoint_dir),
            num_train_epochs=self.config.epochs,
            per_device_train_batch_size=self.config.batch_size,
            per_device_eval_batch_size=self.config.batch_size,
            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
            learning_rate=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
            warmup_steps=self.config.warmup_ratio,
            lr_scheduler_type=self.config.lr_scheduler,
            max_grad_norm=self.config.max_grad_norm,
            logging_steps=self.config.logging_steps,
            eval_strategy="steps",
            eval_steps=self.config.eval_steps,
            save_strategy="steps",
            save_steps=self.config.eval_steps,
            save_total_limit=2,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            fp16=cuda,
            optim="paged_adamw_8bit" if self.method == "qlora" else "adamw_torch",
            train_sampling_strategy="group_by_length",
            dataloader_pin_memory=cuda,
            report_to="none",
            seed=self.config.seed,
        )
        trainer = Trainer(
            model=self.model,
            args=args,
            train_dataset=self.train_dataset,
            eval_dataset=self.eval_dataset,
            data_collator=DataCollatorForSeq2Seq(self.tokenizer, padding=True, label_pad_token_id=IGNORE_INDEX),
        )
        train_result = trainer.train()
        eval_metrics = trainer.evaluate()

        trainer.model.save_pretrained(self.config.adapter_dir)
        self.tokenizer.save_pretrained(self.config.adapter_dir)
        logger.info(f"LoRA adapter saved at {self.config.adapter_dir} ({get_size(self.config.adapter_dir)})")

        history = {
            "method": self.method,
            "base_model": self.config.base_model,
            "trainable_parameters": self.trainable_parameters,
            "train_metrics": train_result.metrics,
            "eval_metrics": eval_metrics,
            "eval_perplexity": round(math.exp(eval_metrics["eval_loss"]), 4),
            "best_checkpoint": trainer.state.best_model_checkpoint,
            "log_history": trainer.state.log_history,
        }
        save_json(self.config.history_file, history)

        del trainer, self.model
        gc.collect()
        if cuda:
            torch.cuda.empty_cache()
