from llmFineTuner.config.configuration import ConfigurationManager
from llmFineTuner.components.data_ingestion import DataIngestion
from llmFineTuner import logger


STAGE_NAME = "Data Ingestion stage"


class DataIngestionTrainingPipeline:
    def main(self):
        config = ConfigurationManager()
        data_ingestion = DataIngestion(config=config.get_data_ingestion_config())
        data_ingestion.download_dataset()
        data_ingestion.split_dataset()


if __name__ == "__main__":
    try:
        logger.info(f">>>>>> stage {STAGE_NAME} started <<<<<<")
        DataIngestionTrainingPipeline().main()
        logger.info(f">>>>>> stage {STAGE_NAME} completed <<<<<<\n\nx==========x")
    except Exception as e:
        logger.exception(e)
        raise e
