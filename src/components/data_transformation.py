import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime
from dataclasses import dataclass
from src.logger import logging
from src.exception import CustomException
from src.utils.main_utils import MainUtils
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, PowerTransformer

@dataclass
class DataTransformationConfig:
    artifact_dir = os.path.join("artifacts")
    ingested_train_path = os.path.join(artifact_dir,"application_train.csv")
    ingested_test_path = os.path.join(artifact_dir,"application_test.csv")
    transformed_train_file_path = os.path.join(artifact_dir, 'train.npy')
    transformed_test_file_path = os.path.join(artifact_dir, 'test.npy')
    transformed_train_csv_path = os.path.join(artifact_dir, 'train_processed.csv')
    transformed_test_csv_path = os.path.join(artifact_dir, 'test_processed.csv')
    transformed_object_file_path = os.path.join(artifact_dir, 'preprocessor.pkl')

class DataTransformation:
    def __init__(self, config: DataTransformationConfig):
        self.config = config
        os.makedirs(self.config.artifact_dir, exist_ok=True)
        self.utils = MainUtils()

    def get_preprocessor(self, df: pd.DataFrame) -> ColumnTransformer:
        numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()

        outlier_cols = ['Wines', 'Fruits', 'Meat', 'Fish', 'Sweets', 'Gold', 'Age', 'Total_Spending']
        numeric_cols = [col for col in numeric_cols if col not in outlier_cols]

        numeric_pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])

        outlier_pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('power_transformer', PowerTransformer())
        ])

        preprocessor = ColumnTransformer([
            ('numeric', numeric_pipeline, numeric_cols),
            ('outliers', outlier_pipeline, outlier_cols)
        ])

        return preprocessor

    def initiate_data_transformation(self):
        try:
            logging.info("Reading train and test data")
            train_df = pd.read_csv(self.config.ingested_train_path)
            test_df = pd.read_csv(self.config.ingested_test_path)

            # No feature creation step - data assumed preprocessed

            X_train = train_df.drop(columns=['cluster'])
            y_train = train_df['cluster']

            X_test = test_df.drop(columns=['cluster'])
            y_test = test_df['cluster']

            logging.info("Creating preprocessor pipeline")
            preprocessor = self.get_preprocessor(X_train)

            logging.info("Fitting preprocessor and transforming data")
            X_train_transformed = preprocessor.fit_transform(X_train)
            X_test_transformed = preprocessor.transform(X_test)

            transformed_cols = list(X_train.select_dtypes(include=['int64', 'float64']).columns)
            X_train_transformed_df = pd.DataFrame(X_train_transformed, columns=transformed_cols, index=X_train.index)
            X_test_transformed_df = pd.DataFrame(X_test_transformed, columns=transformed_cols, index=X_test.index)

            self.utils.save_object(self.config.transformed_object_file_path, preprocessor)
            logging.info(f"Saved preprocessor at {self.config.transformed_object_file_path}")

          
            np.save(self.config.transformed_train_file_path, np.c_[X_train_transformed, y_train.values])
            np.save(self.config.transformed_test_file_path, np.c_[X_test_transformed, y_test.values])

            return (
                X_train_transformed_df,
                X_test_transformed_df,
                y_train,
                y_test,
                self.config.transformed_object_file_path,
            )

        except Exception as e:
            logging.error(f"Error in data transformation: {e}")
            raise CustomException(e, sys) from e


