from huggingface_hub import snapshot_download

from llmFineTuner import logger
from llmFineTuner.config.configuration import ConfigurationManager


def download_base_model() -> str:
    base_model = ConfigurationManager().get_generation_config().base_model
    path = snapshot_download(base_model, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"])
    logger.info(f"Base model {base_model} cached at {path}")
    return path


if __name__ == "__main__":
    download_base_model()
