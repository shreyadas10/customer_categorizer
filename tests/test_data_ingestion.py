import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.components.data_ingestion import DataIngestion

if __name__ == '__main__':
    dataset_path = "data/clustered_data.csv"

    ingestion = DataIngestion(data_path=dataset_path)

    try:
        train_path, test_path = ingestion.initiate_data_ingestion()
        print(f"\n  Data ingestion successful!")
        print(f"Train data saved to: {train_path}")
        print(f"Test data saved to: {test_path}\n")
    except Exception as e:
        print(f"\n  Data ingestion failed: {e}\n")
