import json

import boto3
import pytest
from moto import mock_aws

from llmFineTuner.cloud_storage.s3_storage import S3Storage
from llmFineTuner.components.model_pusher import ModelPusher
from llmFineTuner.entity.config_entity import ModelPusherConfig

BUCKET = "test-model-bucket"
PREFIX = "qa-assistant/adapter"


@pytest.fixture
def s3(monkeypatch):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "testing")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "testing")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    with mock_aws():
        boto3.client("s3", region_name="us-east-1").create_bucket(Bucket=BUCKET)
        yield S3Storage(BUCKET, region_name="us-east-1")


def make_adapter(directory, marker="v1"):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "Qwen/Qwen2.5-0.5B-Instruct"}))
    (directory / "adapter_model.safetensors").write_text(marker)
    return directory


def test_upload_download_roundtrip_removes_stale_files(s3, tmp_path):
    local = make_adapter(tmp_path / "adapter")
    (local / "stale.txt").write_text("old")
    s3.upload_directory(local, PREFIX)
    (local / "stale.txt").unlink()
    s3.upload_directory(local, PREFIX)

    assert s3.is_available()
    assert s3.prefix_exists(PREFIX)
    assert sorted(k.split("/")[-1] for k in s3.list_keys(PREFIX)) == ["adapter_config.json", "adapter_model.safetensors"]

    downloaded = tmp_path / "downloaded"
    s3.download_directory(PREFIX, downloaded)
    assert (downloaded / "adapter_model.safetensors").read_text() == "v1"


def test_missing_bucket_is_reported_unavailable(s3):
    assert not S3Storage("missing-bucket", region_name="us-east-1").is_available()


def write_evaluation(path, accepted):
    metrics = {"rougeL": 0.4, "perplexity": 3.5}
    path.write_text(json.dumps({"is_model_accepted": accepted, "selection_metric": "rougeL", "models": {"fine_tuned": metrics, "base": metrics}}))


def pusher_config(tmp_path, bucket):
    return ModelPusherConfig(
        root_dir=tmp_path,
        adapter_dir=make_adapter(tmp_path / "trained", marker="new"),
        serving_model_dir=tmp_path / "model" / "adapter",
        evaluation_report_file=tmp_path / "evaluation.json",
        report_file=tmp_path / "pusher.json",
        bucket_name=bucket,
        s3_model_prefix=PREFIX,
    )


def test_model_pusher_publishes_accepted_adapter(s3, tmp_path):
    config = pusher_config(tmp_path, BUCKET)
    write_evaluation(config.evaluation_report_file, accepted=True)
    report = ModelPusher(config).push()

    assert report["published_locally"] and report["published_to_s3"]
    assert (config.serving_model_dir / "model_card.json").exists()
    keys = s3.list_keys(PREFIX)
    assert f"{PREFIX}/adapter_model.safetensors" in keys
    assert f"{PREFIX}/model_card.json" in keys


def test_model_pusher_keeps_production_when_rejected(tmp_path):
    config = pusher_config(tmp_path, None)
    write_evaluation(config.evaluation_report_file, accepted=False)
    report = ModelPusher(config).push()

    assert not report["published_locally"] and not report["published_to_s3"]
    assert not config.serving_model_dir.exists()


def test_prediction_pipeline_downloads_adapter_from_s3(s3, tmp_path):
    from llmFineTuner.config.configuration import ConfigurationManager
    from llmFineTuner.pipeline.prediction import PredictionPipeline
    from dataclasses import replace

    s3.upload_directory(make_adapter(tmp_path / "published", marker="from-s3"), PREFIX)
    config = replace(
        ConfigurationManager().get_generation_config(),
        bucket_name=BUCKET,
        serving_model_dir=tmp_path / "model" / "adapter",
        trained_adapter_dir=tmp_path / "missing",
    )
    pipeline = PredictionPipeline(config)
    adapter_dir = pipeline.resolve_adapter()

    assert adapter_dir == config.serving_model_dir
    assert pipeline.adapter_source == f"s3://{BUCKET}/{PREFIX}"
    assert (adapter_dir / "adapter_model.safetensors").read_text() == "from-s3"
