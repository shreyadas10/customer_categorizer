

import os
import sys
import numpy as np
import pandas as pd
from dataclasses import dataclass
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from src.logger import logging
from src.exception import CustomException
from src.utils.main_utils import MainUtils
from sklearn.multiclass import OneVsRestClassifier

@dataclass
class ModelTrainerConfig:
    artifact_dir = os.path.join("artifacts")
    model_file_path = os.path.join(artifact_dir, "model.pkl")

class ModelTrainer:
    def __init__(self, config: ModelTrainerConfig):
        self.config = config
        os.makedirs(self.config.artifact_dir, exist_ok=True)
        self.utils = MainUtils()

    def initiate_model_training(self, X_train: pd.DataFrame, X_test: pd.DataFrame, y_train: pd.Series, y_test: pd.Series):
        try:
            logging.info("Starting model training with Logistic Regression")
            
            # Convert DataFrame to numpy arrays if necessary
            if isinstance(X_train, pd.DataFrame):
                X_train_np = X_train.values
            else:
                X_train_np = X_train
                
            if isinstance(X_test, pd.DataFrame):
                X_test_np = X_test.values
            else:
                X_test_np = X_test

            model = OneVsRestClassifier(LogisticRegression(  C = 30.538555088334185,max_iter = 500,solver = 'liblinear',random_state=42))
            model.fit(X_train_np, y_train)

            logging.info("Model training completed. Evaluating on test data.")
            y_pred = model.predict(X_test_np)

            accuracy = accuracy_score(y_test, y_pred)
            report = classification_report(y_test, y_pred)

            logging.info(f"Model Accuracy: {accuracy}")
            logging.info(f"Classification Report:\n{report}")

            # Save the trained model
            self.utils.save_object(self.config.model_file_path, model)
            logging.info(f"Model saved at {self.config.model_file_path}")

            return accuracy, report, self.config.model_file_path

        except Exception as e:
            logging.error(f"Error in model training: {e}")
            raise CustomException(e, sys) from e
