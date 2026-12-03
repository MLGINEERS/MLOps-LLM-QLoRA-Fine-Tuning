from llmFineTuner import logger
from llmFineTuner.pipeline.stage_01_data_ingestion import DataIngestionTrainingPipeline
from llmFineTuner.pipeline.stage_02_data_validation import DataValidationTrainingPipeline
from llmFineTuner.pipeline.stage_03_data_transformation import DataTransformationTrainingPipeline
from llmFineTuner.pipeline.stage_04_model_trainer import ModelTrainerTrainingPipeline
from llmFineTuner.pipeline.stage_05_model_evaluation import ModelEvaluationTrainingPipeline
from llmFineTuner.pipeline.stage_06_model_pusher import ModelPusherTrainingPipeline


STAGES = [
    ("Data Ingestion stage", DataIngestionTrainingPipeline),
    ("Data Validation stage", DataValidationTrainingPipeline),
    ("Data Transformation stage", DataTransformationTrainingPipeline),
    ("Model Trainer stage", ModelTrainerTrainingPipeline),
    ("Model Evaluation stage", ModelEvaluationTrainingPipeline),
    ("Model Pusher stage", ModelPusherTrainingPipeline),
]


def run_training_pipeline():
    for stage_name, pipeline in STAGES:
        try:
            logger.info("*******************")
            logger.info(f">>>>>> stage {stage_name} started <<<<<<")
            pipeline().main()
            logger.info(f">>>>>> stage {stage_name} completed <<<<<<\n\nx==========x")
        except Exception as e:
            logger.exception(e)
            raise e


if __name__ == "__main__":
    run_training_pipeline()
