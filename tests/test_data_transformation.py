
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.components.data_transformation import DataTransformation, DataTransformationConfig

if __name__ == "__main__":
    try:
        print("Starting data transformation...")
        config = DataTransformationConfig() 
        transformer = DataTransformation(config=config)
        # train_path, test_path, preprocessor_path = transformer.initiate_data_transformation()
        X_train, X_test, y_train, y_test, preprocessor_path = transformer.initiate_data_transformation()

        print(f"Transformed train saved to: {X_train}")
        print(f"Transformed test saved to: {X_test}")
        print(f"Preprocessor saved to: {preprocessor_path}")
        print("Data transformation completed successfully!")
    except Exception as e:
        print(f"Data transformation failed: {e}")
