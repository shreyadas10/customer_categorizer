import os
import sys
import pandas as pd
from src.logger import logging
from src.exception import CustomException
from src.utils.main_utils import MainUtils

class PredictPipeline:
    def __init__(self, model_path: str, preprocessor_path: str):
        self.model_path = model_path
        self.preprocessor_path = preprocessor_path
        self.utils = MainUtils()

        try:
            logging.info("Loading model and preprocessor for prediction")
            self.model = self.utils.load_object(self.model_path)
            self.preprocessor = self.utils.load_object(self.preprocessor_path)
            logging.info("Model and preprocessor loaded successfully")
        except Exception as e:
            logging.error(f"Failed to load model or preprocessor: {e}")
            raise CustomException(e, sys) from e

    def predict(self, input_df: pd.DataFrame):
        try:
            logging.info("Starting prediction pipeline")

            # Transform input data using preprocessor
            X_transformed = self.preprocessor.transform(input_df)

            # Predict with the model
            predictions = self.model.predict(X_transformed)

            logging.info("Prediction completed successfully")
            return predictions

        except Exception as e:
            logging.error(f"Error during prediction: {e}")
            raise CustomException(e, sys) from e

if __name__ == "__main__":
    # Quick standalone test (adjust path or input accordingly)
    try:
        sample_input_path = os.path.join("artifacts", "sample_input.csv")
        input_data = pd.read_csv(sample_input_path)

        model_path = os.path.join("artifacts", "model.pkl")
        preprocessor_path = os.path.join("artifacts", "preprocessor.pkl")

        predictor = PredictPipeline(model_path=model_path, preprocessor_path=preprocessor_path)
        preds = predictor.predict(input_data)

        print(f"Predictions:\n{preds}")

    except Exception as e:
        print(f"Prediction failed: {e}")
