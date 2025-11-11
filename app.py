

from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd
import numpy as np

app = Flask(__name__)

# Load all saved artifacts
model = joblib.load('D:/regression_project_1/artifacts/model.pkl')
scaler = joblib.load('D:/regression_project_1/artifacts/scaler.pkl')
encoder = joblib.load('D:/regression_project_1/artifacts/encoder.pkl')
pca = joblib.load('D:/regression_project_1/artifacts/pca.pkl')

@app.route('/')
def home():
    return render_template('index.html')


@app.route("/predict", methods=['POST'])
def predict():
    data = request.form
    
    # Convert input to DataFrame
    df = pd.DataFrame([data])
    
    # --- Step 1: Create location feature ---
    cols = ["latitude", "longitude"]
    df_scaled = scaler.transform(df[cols])
    df_pca = pca.transform(df_scaled)
    df["location"] = df_pca
    
    # --- Step 2: Encode categorical column ---
    df['ocean_proximity'] = encoder.transform(df['ocean_proximity'].values)
    
    # --- Step 3: Select model input columns ---
    numeric_columns = [
        "housing_median_age", "total_rooms", "population", "households",
        "median_income", "ocean_proximity", "location"
    ]
    
    # --- Step 4: Make prediction ---
    prediction = model.predict(df[numeric_columns])
    
    # --- Step 5: Return result as JSON ---
    return f"Predicted House Price: {float(prediction[0])}"

if __name__ == "__main__":
    app.run(debug=True)



