import os
import sys
import pandas as pd
from sklearn.model_selection import train_test_split
from src.logger import logging
from src.exception import CustomException

class DataIngestion:
    def __init__(self, data_path: str):
        self.data_path = data_path
        self.artifact_dir = "artifacts"
        self.train_file_name = "application_train.csv"
        self.test_file_name = "application_test.csv"

    def initiate_data_ingestion(self):
        logging.info("Starting Data Ingestion Process")

        try:
            
            os.makedirs(self.artifact_dir, exist_ok=True)

            # Load the raw dataset
            df = pd.read_csv(self.data_path)
            logging.info(f"Loaded data from {self.data_path}. Shape: {df.shape}")

            # Split into train and test
            train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)
            logging.info("Train-test split completed")

            # Define save paths
            train_path = os.path.join(self.artifact_dir, self.train_file_name)
            test_path = os.path.join(self.artifact_dir, self.test_file_name)

            # Save train and test data
            train_df.to_csv(train_path, index=False)
            test_df.to_csv(test_path, index=False)
            logging.info(f"Train data saved to: {train_path}")
            logging.info(f"Test data saved to: {test_path}")

            return train_path, test_path

        except Exception as e:
            logging.error("Error during data ingestion")
            raise CustomException(str(e), sys)

            
