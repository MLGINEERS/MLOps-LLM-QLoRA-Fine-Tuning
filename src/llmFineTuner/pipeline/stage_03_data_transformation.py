from llmFineTuner.config.configuration import ConfigurationManager
from llmFineTuner.components.data_transformation import DataTransformation
from llmFineTuner import logger


STAGE_NAME = "Data Transformation stage"


class DataTransformationTrainingPipeline:
    def main(self):
        config = ConfigurationManager()
        data_transformation = DataTransformation(config=config.get_data_transformation_config())
        data_transformation.transform()


if __name__ == "__main__":
    try:
        logger.info(f">>>>>> stage {STAGE_NAME} started <<<<<<")
        DataTransformationTrainingPipeline().main()
        logger.info(f">>>>>> stage {STAGE_NAME} completed <<<<<<\n\nx==========x")
    except Exception as e:
        logger.exception(e)
        raise e
