# from flask import Flask, request, jsonify, render_template
# import pandas as pd
# from src.pipeline.predict_pipeline import PredictPipeline
# import os

# app = Flask(__name__)

# model_path = os.path.join("artifacts", "model.pkl")
# preprocessor_path = os.path.join("artifacts", "preprocessor.pkl")
# predictor = PredictPipeline(model_path=model_path, preprocessor_path=preprocessor_path)

# @app.route("/")
# def home():
#     return render_template("form.html")

# @app.route("/predict", methods=["POST"])
# def predict():
#     if 'file' not in request.files:
#         return "No file part in the request", 400
#     file = request.files['file']
#     if file.filename == '':
#         return "No selected file", 400

#     try:
#         # Read uploaded CSV into DataFrame
#         input_df = pd.read_csv(file)

#         # Predict
#         preds = predictor.predict(input_df)

#         # Send predictions to a new page
#         return render_template("upload.html", predictions=preds.tolist())

#     except Exception as e:
#         return f"Error during prediction: {e}", 500

# if __name__ == "__main__":
#     app.run(debug=True)


# from flask import Flask, request, jsonify, render_template
# import pandas as pd
# from src.pipeline.predict_pipeline import PredictPipeline
# import os

# app = Flask(__name__)

# model_path = os.path.join("artifacts", "model.pkl")
# preprocessor_path = os.path.join("artifacts", "preprocessor.pkl")
# predictor = PredictPipeline(model_path=model_path, preprocessor_path=preprocessor_path)

# @app.route("/")
# def home():
#     return render_template("form.html")

# @app.route("/predict", methods=["POST"])
# def predict():
#     if 'file' not in request.files:
#         return "No file part in the request", 400
#     file = request.files['file']
#     if file.filename == '':
#         return "No selected file", 400

#     try:
#         input_df = pd.read_csv(file)

#         preds = predictor.predict(input_df)

#         return render_template("upload.html", predictions=preds.tolist())

#     except Exception as e:
#         return f"Error during prediction: {e}", 500

# @app.route("/predict_default")
# def predict_default():
#     try:
#         sample_input_path = os.path.join("artifacts", "application_test.csv")
#         input_df = pd.read_csv(sample_input_path)

#         # Drop target column if present
#         if 'cluster' in input_df.columns:
#             input_df = input_df.drop(columns=['cluster'])

#         preds = predictor.predict(input_df)

#         return render_template("upload.html", predictions=preds.tolist())
#     except Exception as e:
#         return f"Error during default prediction: {e}", 500

# if __name__ == "__main__":
#     app.run(debug=True)

# from flask import Flask, render_template, request
# import pandas as pd
# import os

# from src.pipeline.predict_pipeline import PredictPipeline

# app = Flask(__name__)

# MODEL_PATH = os.path.join("artifacts", "model.pkl")
# PREPROCESSOR_PATH = os.path.join("artifacts", "preprocessor.pkl")

# predictor = PredictPipeline(model_path=MODEL_PATH, preprocessor_path=PREPROCESSOR_PATH)

# FEATURES = [
#     'Age', 'Education', 'Marital Status', 'Parental Status', 'Children', 'Income', 'Total Spending',
#     'Days_as_Customer', 'Recency', 'Wines', 'Fruits', 'Meat', 'Fish', 'Sweets', 'Gold',
#     'Web', 'Catalog', 'Store', 'Discount Purchases', 'Total Promo', 'NumWebVisitsMonth'
# ]

# @app.route("/", methods=["GET", "POST"])
# def home():
#     if request.method == "POST":
#         try:
#             input_data = {}
#             for feature in FEATURES:
#                 val = request.form.get(feature)
#                 if val is None or val.strip() == '':
#                     return f"Missing value for {feature}", 400
#                 input_data[feature] = [float(val)]

#             input_df = pd.DataFrame(input_data)

#             prediction = predictor.predict(input_df)
#             pred_value = int(prediction[0])

#             return render_template("upload.html", prediction=pred_value)

#         except Exception as e:
#             return f"Error during prediction: {e}"

#     # GET request
#     return render_template("form.html", features=FEATURES)


# if __name__ == "__main__":
#     app.run(debug=True)

from flask import Flask, render_template, request
import pandas as pd
import os

from src.pipeline.predict_pipeline import PredictPipeline

app = Flask(__name__)

MODEL_PATH = os.path.join("artifacts", "model.pkl")
PREPROCESSOR_PATH = os.path.join("artifacts", "preprocessor.pkl")

predictor = PredictPipeline(model_path=MODEL_PATH, preprocessor_path=PREPROCESSOR_PATH)

# Map user-friendly form field names (with spaces) to model's expected column names (with underscores)
COLUMN_MAPPING = {
    'Age': 'Age',
    'Education': 'Education',
    'Marital Status': 'Marital Status',
    'Parental Status': 'Parental Status',
    'Children': 'Children',
    'Income': 'Income',
    'Total Spending': 'Total_Spending',
    'Days_as_Customer': 'Days_as_Customer',
    'Recency': 'Recency',
    'Wines': 'Wines',
    'Fruits': 'Fruits',
    'Meat': 'Meat',
    'Fish': 'Fish',
    'Sweets': 'Sweets',
    'Gold': 'Gold',
    'Web': 'Web',
    'Catalog': 'Catalog',
    'Store': 'Store',
    'Discount Purchases': 'Discount Purchases',
    'Total Promo': 'Total Promo',
    'NumWebVisitsMonth': 'NumWebVisitsMonth'
}


@app.route("/", methods=["GET", "POST"])
def home():
    if request.method == "POST":
        try:
            input_data = {}
            for form_label, col_name in COLUMN_MAPPING.items():
                val = request.form.get(form_label)
                if val is None or val.strip() == '':
                    return f"Missing value for {form_label}", 400
                input_data[col_name] = [float(val)]

            input_df = pd.DataFrame(input_data)

            prediction = predictor.predict(input_df)
            pred_value = int(prediction[0])

            return render_template("upload.html", prediction=pred_value)

        except Exception as e:
            return f"Error during prediction: {e}"

    # GET request — send user-friendly feature list for the form
    return render_template("form.html", features=list(COLUMN_MAPPING.keys()))


if __name__ == "__main__":
    app.run(debug=True)