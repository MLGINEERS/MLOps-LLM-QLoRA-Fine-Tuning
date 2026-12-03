from llmFineTuner.config.configuration import ConfigurationManager
from llmFineTuner.components.data_validation import DataValidation
from llmFineTuner import logger


STAGE_NAME = "Data Validation stage"


class DataValidationTrainingPipeline:
    def main(self):
        config = ConfigurationManager()
        data_validation = DataValidation(config=config.get_data_validation_config())
        if not data_validation.validate():
            raise ValueError("Data validation failed, check artifacts/data_validation/report.json")


if __name__ == "__main__":
    try:
        logger.info(f">>>>>> stage {STAGE_NAME} started <<<<<<")
        DataValidationTrainingPipeline().main()
        logger.info(f">>>>>> stage {STAGE_NAME} completed <<<<<<\n\nx==========x")
    except Exception as e:
        logger.exception(e)
        raise e
