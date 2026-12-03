from llmFineTuner import logger
from llmFineTuner.entity.config_entity import DataTransformationConfig
from llmFineTuner.utils.common import read_jsonl, write_jsonl, save_json, load_json
from llmFineTuner.utils.modeling import load_tokenizer
from llmFineTuner.utils.prompting import normalize_text, normalize_choice
from llmFineTuner.utils.tokenization import count_tokens


class DataTransformation:
    def __init__(self, config: DataTransformationConfig):
        self.config = config
        self.tokenizer = load_tokenizer(self.config.base_model)

    def check_validation_status(self):
        report = load_json(self.config.validation_report_file)
        if not report.validation_status:
            raise ValueError(f"Data validation failed, transformation aborted: {report.errors}")

    def clean_record(self, record: dict):
        question = normalize_text(record.get("question"))
        answer = normalize_text(record.get("answer"))
        if len(question) < self.config.min_question_chars or len(answer) < self.config.min_answer_chars:
            return None
        prompt = self.config.prompt
        return {
            "question": question,
            "answer": answer,
            "topic": normalize_text(record.get("topic")) or "Unknown",
            "level": normalize_choice(record.get("level"), prompt.levels, prompt.default_level),
            "style": normalize_choice(record.get("style"), self.config.styles, prompt.default_style),
        }

    def _transform(self, records: list, excluded_questions: set):
        stats = {"input": len(records), "too_short": 0, "duplicates": 0, "overlap_with_train": 0, "too_long": 0}
        seen_pairs = set()
        questions = set()
        output = []
        for record in records:
            cleaned = self.clean_record(record)
            if cleaned is None:
                stats["too_short"] += 1
                continue
            question_key = cleaned["question"].lower()
            pair_key = (question_key, cleaned["style"])
            if question_key in excluded_questions:
                stats["overlap_with_train"] += 1
                continue
            if pair_key in seen_pairs:
                stats["duplicates"] += 1
                continue
            cleaned["num_tokens"] = count_tokens(self.tokenizer, self.config.prompt, cleaned)
            if cleaned["num_tokens"] > self.config.max_seq_length:
                stats["too_long"] += 1
                continue
            seen_pairs.add(pair_key)
            questions.add(question_key)
            output.append(cleaned)
        stats["output"] = len(output)
        return output, stats, questions

    def transform(self):
        self.check_validation_status()
        train_records, train_stats, train_questions = self._transform(read_jsonl(self.config.input_train_file), set())
        test_records, test_stats, _ = self._transform(read_jsonl(self.config.input_test_file), train_questions)

        write_jsonl(self.config.train_data_file, train_records)
        write_jsonl(self.config.test_data_file, test_records)

        token_counts = [r["num_tokens"] for r in train_records]
        report = {
            "train": train_stats,
            "test": test_stats,
            "max_seq_length": self.config.max_seq_length,
            "train_tokens": {
                "mean": round(sum(token_counts) / max(len(token_counts), 1), 2),
                "max": max(token_counts, default=0),
                "total": sum(token_counts),
            },
        }
        save_json(self.config.report_file, report)
        logger.info(f"Data transformation finished: {train_stats['output']} train and {test_stats['output']} test records")
