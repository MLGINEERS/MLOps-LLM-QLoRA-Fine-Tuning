from llmFineTuner.config.configuration import ConfigurationManager
from llmFineTuner.components.model_evaluation import ModelEvaluation
from llmFineTuner import logger


STAGE_NAME = "Model Evaluation stage"


class ModelEvaluationTrainingPipeline:
    def main(self):
        config = ConfigurationManager()
        model_evaluation = ModelEvaluation(config=config.get_model_evaluation_config())
        model_evaluation.evaluate()


if __name__ == "__main__":
    try:
        logger.info(f">>>>>> stage {STAGE_NAME} started <<<<<<")
        ModelEvaluationTrainingPipeline().main()
        logger.info(f">>>>>> stage {STAGE_NAME} completed <<<<<<\n\nx==========x")
    except Exception as e:
        logger.exception(e)
        raise e
