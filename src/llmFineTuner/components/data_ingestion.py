import json
import math

import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split

from llmFineTuner import logger
from llmFineTuner.entity.config_entity import DataIngestionConfig
from llmFineTuner.utils.common import write_jsonl, read_jsonl, get_size
from llmFineTuner.utils.prompting import normalize_text


def to_text(value):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


class DataIngestion:
    def __init__(self, config: DataIngestionConfig):
        self.config = config

    def download_dataset(self):
        frames = []
        for style, data_file in self.config.answer_files.items():
            logger.info(f"Downloading {data_file} from {self.config.dataset_name}")
            dataset = load_dataset(self.config.dataset_name, data_files=data_file, split="train")
            frame = dataset.to_pandas()
            frame["style"] = style
            frames.append(frame)
            logger.info(f"{len(frame)} rows loaded with style '{style}'")

        records = pd.concat(frames, ignore_index=True).to_dict(orient="records")
        records = [{key: to_text(value) for key, value in record.items()} for record in records]
        write_jsonl(self.config.raw_data_file, records)
        logger.info(f"Raw dataset saved at {self.config.raw_data_file} ({get_size(self.config.raw_data_file)})")

    def split_dataset(self):
        df = pd.DataFrame(read_jsonl(self.config.raw_data_file))
        groups = df["question"].map(lambda q: normalize_text(q).lower())
        unique_groups = groups.drop_duplicates()

        train_groups, test_groups = train_test_split(
            unique_groups,
            test_size=self.config.test_size,
            random_state=self.config.seed,
        )
        test_mask = groups.isin(set(test_groups))
        train_df = df[~test_mask]
        test_df = df[test_mask]

        write_jsonl(self.config.train_data_file, train_df.to_dict(orient="records"))
        write_jsonl(self.config.test_data_file, test_df.to_dict(orient="records"))
        logger.info(
            f"Grouped train/test split done: {len(train_df)} train rows ({len(train_groups)} questions), "
            f"{len(test_df)} test rows ({len(test_groups)} questions)"
        )
