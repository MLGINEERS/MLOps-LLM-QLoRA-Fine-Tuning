import os
from pathlib import Path

from llmFineTuner.constants import CONFIG_FILE_PATH, PARAMS_FILE_PATH, SCHEMA_FILE_PATH
from llmFineTuner.utils.common import read_yaml, create_directories
from llmFineTuner.entity.config_entity import (
    PromptConfig,
    DataIngestionConfig,
    DataValidationConfig,
    DataTransformationConfig,
    ModelTrainerConfig,
    ModelEvaluationConfig,
    ModelPusherConfig,
    GenerationConfig,
)


class ConfigurationManager:
    def __init__(self, config_filepath=CONFIG_FILE_PATH, params_filepath=PARAMS_FILE_PATH, schema_filepath=SCHEMA_FILE_PATH):
        self.config = read_yaml(Path(config_filepath))
        self.params = read_yaml(Path(params_filepath))
        self.schema = read_yaml(Path(schema_filepath))
        create_directories([self.config.artifacts_root], verbose=False)

    @staticmethod
    def bucket_name():
        return os.getenv("MODEL_BUCKET_NAME") or None

    def get_prompt_config(self) -> PromptConfig:
        return PromptConfig(
            system_prompt=self.params.SYSTEM_PROMPT,
            default_level=self.params.DEFAULT_LEVEL,
            default_style=self.params.DEFAULT_STYLE,
            levels=list(self.schema.levels),
            style_instructions=dict(self.params.STYLE_INSTRUCTIONS),
        )

    def get_data_ingestion_config(self) -> DataIngestionConfig:
        config = self.config.data_ingestion
        create_directories([config.root_dir])
        return DataIngestionConfig(
            root_dir=Path(config.root_dir),
            dataset_name=config.dataset_name,
            answer_files=dict(config.answer_files),
            raw_data_file=Path(config.raw_data_file),
            train_data_file=Path(config.train_data_file),
            test_data_file=Path(config.test_data_file),
            test_size=self.params.DATA.TEST_SIZE,
            seed=self.params.SEED,
        )

    def get_data_validation_config(self) -> DataValidationConfig:
        config = self.config.data_validation
        ingestion = self.config.data_ingestion
        create_directories([config.root_dir])
        return DataValidationConfig(
            root_dir=Path(config.root_dir),
            schema_file=Path(config.schema_file),
            raw_data_file=Path(ingestion.raw_data_file),
            train_data_file=Path(ingestion.train_data_file),
            test_data_file=Path(ingestion.test_data_file),
            report_file=Path(config.report_file),
        )

    def get_data_transformation_config(self) -> DataTransformationConfig:
        config = self.config.data_transformation
        ingestion = self.config.data_ingestion
        params = self.params
        create_directories([config.root_dir])
        return DataTransformationConfig(
            root_dir=Path(config.root_dir),
            input_train_file=Path(ingestion.train_data_file),
            input_test_file=Path(ingestion.test_data_file),
            train_data_file=Path(config.train_data_file),
            test_data_file=Path(config.test_data_file),
            report_file=Path(config.report_file),
            validation_report_file=Path(self.config.data_validation.report_file),
            base_model=params.BASE_MODEL,
            prompt=self.get_prompt_config(),
            styles=list(self.schema.styles),
            min_question_chars=params.DATA.MIN_QUESTION_CHARS,
            min_answer_chars=params.DATA.MIN_ANSWER_CHARS,
            max_seq_length=params.DATA.MAX_SEQ_LENGTH,
        )

    def get_model_trainer_config(self) -> ModelTrainerConfig:
        config = self.config.model_trainer
        transformation = self.config.data_transformation
        params = self.params
        create_directories([config.root_dir])
        return ModelTrainerConfig(
            root_dir=Path(config.root_dir),
            checkpoint_dir=Path(config.checkpoint_dir),
            adapter_dir=Path(config.adapter_dir),
            history_file=Path(config.history_file),
            train_data_file=Path(transformation.train_data_file),
            test_data_file=Path(transformation.test_data_file),
            base_model=params.BASE_MODEL,
            prompt=self.get_prompt_config(),
            method=params.FINE_TUNING.METHOD,
            lora_r=params.FINE_TUNING.LORA_R,
            lora_alpha=params.FINE_TUNING.LORA_ALPHA,
            lora_dropout=params.FINE_TUNING.LORA_DROPOUT,
            target_modules=list(params.FINE_TUNING.TARGET_MODULES),
            epochs=params.TRAINING.EPOCHS,
            batch_size=params.TRAINING.BATCH_SIZE,
            gradient_accumulation_steps=params.TRAINING.GRADIENT_ACCUMULATION_STEPS,
            learning_rate=float(params.TRAINING.LEARNING_RATE),
            weight_decay=float(params.TRAINING.WEIGHT_DECAY),
            warmup_ratio=float(params.TRAINING.WARMUP_RATIO),
            lr_scheduler=params.TRAINING.LR_SCHEDULER,
            max_grad_norm=float(params.TRAINING.MAX_GRAD_NORM),
            logging_steps=params.TRAINING.LOGGING_STEPS,
            eval_steps=params.TRAINING.EVAL_STEPS,
            gradient_checkpointing=params.TRAINING.GRADIENT_CHECKPOINTING,
            max_seq_length=params.DATA.MAX_SEQ_LENGTH,
            max_train_samples=params.TRAINING.MAX_TRAIN_SAMPLES,
            max_eval_samples=params.EVALUATION.MAX_EVAL_SAMPLES,
            seed=params.SEED,
        )

    def get_model_evaluation_config(self) -> ModelEvaluationConfig:
        config = self.config.model_evaluation
        params = self.params
        create_directories([config.root_dir])
        return ModelEvaluationConfig(
            root_dir=Path(config.root_dir),
            adapter_dir=Path(self.config.model_trainer.adapter_dir),
            production_adapter_dir=Path(config.production_adapter_dir),
            serving_model_dir=Path(self.config.model_pusher.serving_model_dir),
            test_data_file=Path(self.config.data_transformation.test_data_file),
            predictions_file=Path(config.predictions_file),
            report_file=Path(config.report_file),
            scores_file=Path(config.scores_file),
            base_model=params.BASE_MODEL,
            prompt=self.get_prompt_config(),
            method=params.FINE_TUNING.METHOD,
            num_generation_samples=params.EVALUATION.NUM_GENERATION_SAMPLES,
            batch_size=params.EVALUATION.BATCH_SIZE,
            max_new_tokens=params.EVALUATION.MAX_NEW_TOKENS,
            max_seq_length=params.DATA.MAX_SEQ_LENGTH,
            max_eval_samples=params.EVALUATION.MAX_EVAL_SAMPLES,
            change_threshold=float(params.EVALUATION.CHANGE_THRESHOLD),
            bucket_name=self.bucket_name(),
            s3_model_prefix=self.config.model_pusher.s3_model_prefix,
            seed=params.SEED,
        )

    def get_model_pusher_config(self) -> ModelPusherConfig:
        config = self.config.model_pusher
        create_directories([config.root_dir])
        return ModelPusherConfig(
            root_dir=Path(config.root_dir),
            adapter_dir=Path(self.config.model_trainer.adapter_dir),
            serving_model_dir=Path(config.serving_model_dir),
            evaluation_report_file=Path(self.config.model_evaluation.report_file),
            report_file=Path(config.report_file),
            bucket_name=self.bucket_name(),
            s3_model_prefix=config.s3_model_prefix,
        )

    def get_generation_config(self) -> GenerationConfig:
        params = self.params
        return GenerationConfig(
            base_model=params.BASE_MODEL,
            prompt=self.get_prompt_config(),
            styles=list(self.schema.styles),
            serving_model_dir=Path(self.config.model_pusher.serving_model_dir),
            trained_adapter_dir=Path(self.config.model_trainer.adapter_dir),
            bucket_name=self.bucket_name(),
            s3_model_prefix=self.config.model_pusher.s3_model_prefix,
            max_new_tokens=params.GENERATION.MAX_NEW_TOKENS,
            temperature=float(params.GENERATION.TEMPERATURE),
            top_p=float(params.GENERATION.TOP_P),
            repetition_penalty=float(params.GENERATION.REPETITION_PENALTY),
        )
