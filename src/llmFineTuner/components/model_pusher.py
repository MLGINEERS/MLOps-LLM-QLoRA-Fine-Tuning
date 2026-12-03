import shutil
from datetime import datetime, timezone
from pathlib import Path

from llmFineTuner import logger
from llmFineTuner.cloud_storage.s3_storage import S3Storage
from llmFineTuner.entity.config_entity import ModelPusherConfig
from llmFineTuner.utils.common import load_json, save_json
from llmFineTuner.utils.modeling import adapter_exists


class ModelPusher:
    def __init__(self, config: ModelPusherConfig):
        self.config = config

    def _publish_locally(self, evaluation: dict):
        target = self.config.serving_model_dir
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(self.config.adapter_dir, target)
        metadata = {
            "published_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "selection_metric": evaluation["selection_metric"],
            "metrics": evaluation["models"]["fine_tuned"],
            "base_metrics": evaluation["models"]["base"],
        }
        save_json(Path(target) / "model_card.json", metadata)
        logger.info(f"Adapter published to the serving directory {target}")

    def _publish_to_s3(self) -> bool:
        if not self.config.bucket_name:
            logger.info("MODEL_BUCKET_NAME is not set, skipping the S3 upload")
            return False
        storage = S3Storage(self.config.bucket_name)
        if not storage.is_available():
            return False
        storage.upload_directory(self.config.serving_model_dir, self.config.s3_model_prefix)
        return True

    def push(self) -> dict:
        evaluation = load_json(self.config.evaluation_report_file).to_dict()
        report = {"is_model_accepted": evaluation["is_model_accepted"], "published_locally": False, "published_to_s3": False}

        if not evaluation["is_model_accepted"]:
            logger.info("The fine-tuned adapter was not accepted, the production model stays unchanged")
        elif not adapter_exists(self.config.adapter_dir):
            raise FileNotFoundError(f"No trained adapter found in {self.config.adapter_dir}")
        else:
            self._publish_locally(evaluation)
            report["published_locally"] = True
            report["published_to_s3"] = self._publish_to_s3()
            if report["published_to_s3"]:
                report["s3_uri"] = f"s3://{self.config.bucket_name}/{self.config.s3_model_prefix}"

        save_json(self.config.report_file, report)
        return report
