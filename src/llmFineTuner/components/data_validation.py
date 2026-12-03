import pandas as pd

from llmFineTuner import logger
from llmFineTuner.entity.config_entity import DataValidationConfig
from llmFineTuner.utils.common import read_yaml, read_jsonl, save_json
from llmFineTuner.utils.prompting import normalize_text


class DataValidation:
    def __init__(self, config: DataValidationConfig):
        self.config = config
        self.schema = read_yaml(self.config.schema_file)

    @staticmethod
    def _text_lengths(series: pd.Series) -> dict:
        lengths = series.fillna("").astype(str).str.split().str.len()
        return {
            "mean_words": round(float(lengths.mean()), 2),
            "median_words": float(lengths.median()),
            "max_words": int(lengths.max()),
        }

    @staticmethod
    def _distribution(series: pd.Series) -> dict:
        return {str(k): v for k, v in series.fillna("Unknown").value_counts(normalize=True).round(4).items()}

    @staticmethod
    def _total_variation(train: dict, test: dict) -> float:
        keys = set(train) | set(test)
        return round(0.5 * sum(abs(train.get(k, 0.0) - test.get(k, 0.0)) for k in keys), 4)

    def _drift(self, train_df: pd.DataFrame, test_df: pd.DataFrame, column: str):
        if column not in train_df.columns:
            return None
        return self._total_variation(self._distribution(train_df[column]), self._distribution(test_df[column]))

    def validate(self) -> bool:
        raw_df = pd.DataFrame(read_jsonl(self.config.raw_data_file))
        train_df = pd.DataFrame(read_jsonl(self.config.train_data_file))
        test_df = pd.DataFrame(read_jsonl(self.config.test_data_file))
        errors = []

        missing_columns = [c for c in self.schema.required_columns if c not in raw_df.columns]
        if missing_columns:
            errors.append(f"Missing required columns: {missing_columns}")
            report = {"validation_status": False, "errors": errors}
            save_json(self.config.report_file, report)
            logger.error(f"Data validation failed: {errors}")
            return False

        unexpected_columns = [c for c in raw_df.columns if c not in self.schema.columns]

        if len(raw_df) < self.schema.min_rows:
            errors.append(f"Dataset has {len(raw_df)} rows, expected at least {self.schema.min_rows}")

        missing_ratio = {}
        for column in self.schema.text_columns:
            values = raw_df[column].map(normalize_text)
            missing_ratio[column] = round(float((values == "").mean()), 4)
            if missing_ratio[column] > self.schema.max_missing_ratio:
                errors.append(f"Column {column} has {missing_ratio[column]:.2%} empty values")

        unknown_styles = sorted(set(raw_df["style"].dropna()) - set(self.schema.styles))
        if unknown_styles:
            errors.append(f"Unknown answer styles: {unknown_styles}")

        unknown_levels = {}
        if "level" in raw_df.columns:
            levels = raw_df["level"].fillna("")
            unknown = levels[~levels.isin(self.schema.levels)]
            unknown_levels = {str(k): int(v) for k, v in unknown.value_counts().items()}

        train_questions = set(train_df["question"].map(lambda q: normalize_text(q).lower()))
        test_questions = set(test_df["question"].map(lambda q: normalize_text(q).lower()))
        leaked_questions = len(train_questions & test_questions)
        if leaked_questions:
            errors.append(f"{leaked_questions} questions are present in both train and test splits")

        report = {
            "validation_status": not errors,
            "errors": errors,
            "num_rows": {"raw": len(raw_df), "train": len(train_df), "test": len(test_df)},
            "unique_questions": int(raw_df["question"].nunique()),
            "unexpected_columns": unexpected_columns,
            "missing_ratio": missing_ratio,
            "duplicated_pairs": int(raw_df.duplicated(subset=["question", "answer", "style"]).sum()),
            "unknown_levels": unknown_levels,
            "leaked_questions": leaked_questions,
            "question_length": self._text_lengths(raw_df["question"]),
            "answer_length": self._text_lengths(raw_df["answer"]),
            "answer_length_by_style": {
                style: self._text_lengths(group["answer"]) for style, group in raw_df.groupby("style")
            },
            "style_distribution": self._distribution(raw_df["style"]),
            "level_distribution": self._distribution(raw_df["level"]) if "level" in raw_df else None,
            "num_topics": int(raw_df["topic"].nunique()) if "topic" in raw_df else None,
            "train_test_drift": {
                "style_total_variation": self._drift(train_df, test_df, "style"),
                "level_total_variation": self._drift(train_df, test_df, "level"),
                "topic_total_variation": self._drift(train_df, test_df, "topic"),
            },
        }
        save_json(self.config.report_file, report)

        if errors:
            logger.error(f"Data validation failed: {errors}")
        else:
            logger.info("Data validation passed")
        return not errors
