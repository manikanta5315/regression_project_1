
from flask import Flask, request, render_template
import joblib
import pandas as pd
import numpy as np
import os
import requests
import zipfile

app = Flask(__name__)

# --- Step 1: Function to ensure artifacts are ready ---
def setup_artifacts():
    """giving the drive link for getting the pkl files, not from the local folder 
    because while pushing into git, it has only 100mb permission but model.pkl file exeeds it."""
    
    url = "https://drive.google.com/uc?id=1_WSdxFc_SUikA48tHen_ekDGpg-1CqN1"
    zip_path = "artifacts/artifacts.zip"
    artifacts_path = "artifacts"

    # Create folder if not exists
    os.makedirs(artifacts_path, exist_ok=True)

    # Download and extract only if model.pkl not found
    if not os.path.exists(os.path.join(artifacts_path, "model.pkl")):
        print("Artifacts not found locally. Downloading from Google Drive...")
        response = requests.get(url)
        response.raise_for_status()
        with open(zip_path, "wb") as f:
            f.write(response.content)
        print("Download complete. Extracting...")
        with zipfile.ZipFile(zip_path, "r") as zip_ref:
            zip_ref.extractall(artifacts_path)
        print("Artifacts extracted successfully.")
    else:
        print("Artifacts already available locally.")


# --- Step 2: Call setup before loading models ---
setup_artifacts()

# --- Step 3: Load all saved artifacts ---
model = joblib.load('D:/regression_project_1/artifacts/model.pkl')
scaler = joblib.load('D:/regression_project_1/artifacts/scaler.pkl')
encoder = joblib.load('D:/regression_project_1/artifacts/encoder.pkl')
pca = joblib.load('D:/regression_project_1/artifacts/pca.pkl')


# --- Step 4: Flask routes ---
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

    # --- Step 5: Return result as text ---
    return f"Predicted House Price: {float(prediction[0])}"


if __name__ == "__main__":
    app.run(debug=True)



