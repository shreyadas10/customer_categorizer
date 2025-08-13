
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.components.data_transformation import DataTransformation, DataTransformationConfig
from src.components.model_trainer import ModelTrainer, ModelTrainerConfig

if __name__ == "__main__":
    try:
        print("Starting data transformation...")
        dt_config = DataTransformationConfig()
        dt = DataTransformation(dt_config)
        X_train, X_test, y_train, y_test, preprocessor_path = dt.initiate_data_transformation()
        print("Data transformation completed.")

        print("Starting model training...")
        mt_config = ModelTrainerConfig()
        mt = ModelTrainer(mt_config)
        accuracy, report, model_path = mt.initiate_model_training(X_train, X_test, y_train, y_test)

        print("\nModel Training Completed")
        print(f"Accuracy: {accuracy}")
        print(f"Classification Report:\n{report}")
        print(f"Saved Model Path: {model_path}")

    except Exception as e:
        print(f"Test failed: {e}")

