import os
import sys
from src.logger import logging
from src.exception import CustomException
from src.components.data_transformation import DataTransformation, DataTransformationConfig
from src.components.model_trainer import ModelTrainer, ModelTrainerConfig

class TrainPipeline:
    def __init__(self):
        self.data_transformation_config = DataTransformationConfig()
        self.model_trainer_config = ModelTrainerConfig()

    def run_pipeline(self):
        try:
            logging.info("Starting training pipeline...")

            # Step 1: Data Transformation
            logging.info("Step 1: Data Transformation")
            data_transformer = DataTransformation(self.data_transformation_config)
            X_train, X_test, y_train, y_test, preprocessor_path = data_transformer.initiate_data_transformation()
            logging.info(f"Data transformation complete. Preprocessor saved at: {preprocessor_path}")

            # Step 2: Model Training
            logging.info("Step 2: Model Training")
            model_trainer = ModelTrainer(self.model_trainer_config)
            accuracy, report, model_path = model_trainer.initiate_model_training(X_train, X_test, y_train, y_test)
            logging.info(f"Model training complete. Model saved at: {model_path}")

            logging.info(f"Training pipeline completed successfully.\nAccuracy: {accuracy}\nClassification Report:\n{report}")

            return accuracy, report, model_path, preprocessor_path

        except Exception as e:
            logging.error(f"Error occurred in training pipeline: {e}")
            raise CustomException(e, sys) from e

if __name__ == "__main__":
    pipeline = TrainPipeline()
    pipeline.run_pipeline()
