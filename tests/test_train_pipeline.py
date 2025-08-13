import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.pipeline.train_pipeline import TrainPipeline

if __name__ == "__main__":
    try:
        print("Running training pipeline test...")
        pipeline = TrainPipeline()
        accuracy, report, model_path, preprocessor_path = pipeline.run_pipeline()
        print("\nTraining pipeline test completed successfully!")
        print(f"Accuracy: {accuracy}")
        print(f"Classification Report:\n{report}")
        print(f"Model saved at: {model_path}")
        print(f"Preprocessor saved at: {preprocessor_path}")
    except Exception as e:
        print(f"Training pipeline test failed: {e}")
