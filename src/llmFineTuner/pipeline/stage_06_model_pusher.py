from llmFineTuner.config.configuration import ConfigurationManager
from llmFineTuner.components.model_pusher import ModelPusher
from llmFineTuner import logger


STAGE_NAME = "Model Pusher stage"


class ModelPusherTrainingPipeline:
    def main(self):
        config = ConfigurationManager()
        model_pusher = ModelPusher(config=config.get_model_pusher_config())
        model_pusher.push()


if __name__ == "__main__":
    try:
        logger.info(f">>>>>> stage {STAGE_NAME} started <<<<<<")
        ModelPusherTrainingPipeline().main()
        logger.info(f">>>>>> stage {STAGE_NAME} completed <<<<<<\n\nx==========x")
    except Exception as e:
        logger.exception(e)
        raise e
