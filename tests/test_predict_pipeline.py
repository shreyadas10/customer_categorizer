import sys
import os
import pandas as pd
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.pipeline.predict_pipeline import PredictPipeline

if __name__ == "__main__":
    try:
        print("Testing predict pipeline...")

        # Load sample input data (make sure this CSV exists and matches your training features)
        # sample_input_path = os.path.join("artifacts", "sample_input.csv")
        # input_data = pd.read_csv(sample_input_path)
        
        sample_input_path = os.path.join("artifacts", "application_test.csv") 
        input_data = pd.read_csv(sample_input_path)

        # Drop target column before prediction
        if 'cluster' in input_data.columns:
            input_data = input_data.drop(columns=['cluster'])


        model_path = os.path.join("artifacts", "model.pkl")
        preprocessor_path = os.path.join("artifacts", "preprocessor.pkl")

        predictor = PredictPipeline(model_path=model_path, preprocessor_path=preprocessor_path)
        predictions = predictor.predict(input_data)

        print("Predictions:")
        print(predictions)

        print("Predict pipeline test completed successfully!")
        
        # Load true labels from test set
        true_labels = pd.read_csv(sample_input_path)['cluster']  # Or load separately if target included

        from sklearn.metrics import classification_report, accuracy_score

        print("Accuracy:", accuracy_score(true_labels, predictions))
        print( classification_report(true_labels, predictions))


    except Exception as e:
        print(f"Predict pipeline test failed: {e}")
