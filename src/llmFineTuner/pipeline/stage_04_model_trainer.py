from llmFineTuner.config.configuration import ConfigurationManager
from llmFineTuner.components.model_trainer import ModelTrainer
from llmFineTuner import logger


STAGE_NAME = "Model Trainer stage"


class ModelTrainerTrainingPipeline:
    def main(self):
        config = ConfigurationManager()
        model_trainer = ModelTrainer(config=config.get_model_trainer_config())
        model_trainer.prepare_datasets()
        model_trainer.prepare_model()
        model_trainer.train()


if __name__ == "__main__":
    try:
        logger.info(f">>>>>> stage {STAGE_NAME} started <<<<<<")
        ModelTrainerTrainingPipeline().main()
        logger.info(f">>>>>> stage {STAGE_NAME} completed <<<<<<\n\nx==========x")
    except Exception as e:
        logger.exception(e)
        raise e
