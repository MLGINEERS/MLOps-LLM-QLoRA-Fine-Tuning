from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class PromptConfig:
    system_prompt: str
    default_level: str
    default_style: str
    levels: list
    style_instructions: dict

    def style_instruction(self, style: Optional[str]) -> str:
        return self.style_instructions.get(style or self.default_style, self.style_instructions[self.default_style])


@dataclass(frozen=True)
class DataIngestionConfig:
    root_dir: Path
    dataset_name: str
    answer_files: dict
    raw_data_file: Path
    train_data_file: Path
    test_data_file: Path
    test_size: float
    seed: int


@dataclass(frozen=True)
class DataValidationConfig:
    root_dir: Path
    schema_file: Path
    raw_data_file: Path
    train_data_file: Path
    test_data_file: Path
    report_file: Path


@dataclass(frozen=True)
class DataTransformationConfig:
    root_dir: Path
    input_train_file: Path
    input_test_file: Path
    train_data_file: Path
    test_data_file: Path
    report_file: Path
    validation_report_file: Path
    base_model: str
    prompt: PromptConfig
    styles: list
    min_question_chars: int
    min_answer_chars: int
    max_seq_length: int


@dataclass(frozen=True)
class ModelTrainerConfig:
    root_dir: Path
    checkpoint_dir: Path
    adapter_dir: Path
    history_file: Path
    train_data_file: Path
    test_data_file: Path
    base_model: str
    prompt: PromptConfig
    method: str
    lora_r: int
    lora_alpha: int
    lora_dropout: float
    target_modules: list
    epochs: float
    batch_size: int
    gradient_accumulation_steps: int
    learning_rate: float
    weight_decay: float
    warmup_ratio: float
    lr_scheduler: str
    max_grad_norm: float
    logging_steps: int
    eval_steps: int
    gradient_checkpointing: bool
    max_seq_length: int
    max_train_samples: Optional[int]
    max_eval_samples: Optional[int]
    seed: int


@dataclass(frozen=True)
class ModelEvaluationConfig:
    root_dir: Path
    adapter_dir: Path
    production_adapter_dir: Path
    serving_model_dir: Path
    test_data_file: Path
    predictions_file: Path
    report_file: Path
    scores_file: Path
    base_model: str
    prompt: PromptConfig
    method: str
    num_generation_samples: int
    batch_size: int
    max_new_tokens: int
    max_seq_length: int
    max_eval_samples: Optional[int]
    change_threshold: float
    bucket_name: Optional[str]
    s3_model_prefix: str
    seed: int


@dataclass(frozen=True)
class ModelPusherConfig:
    root_dir: Path
    adapter_dir: Path
    serving_model_dir: Path
    evaluation_report_file: Path
    report_file: Path
    bucket_name: Optional[str]
    s3_model_prefix: str


@dataclass(frozen=True)
class GenerationConfig:
    base_model: str
    prompt: PromptConfig
    styles: list
    serving_model_dir: Path
    trained_adapter_dir: Path
    bucket_name: Optional[str]
    s3_model_prefix: str
    max_new_tokens: int
    temperature: float
    top_p: float
    repetition_penalty: float
