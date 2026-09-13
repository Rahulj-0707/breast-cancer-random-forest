"""
Breast Cancer Prediction using Random Forest

This script:
1. Loads the trained Random Forest model.
2. Loads the feature names used during training.
3. Accepts patient feature values.
4. Predicts Malignant or Benign.
5. Displays the prediction confidence.

Usage:

Interactive prediction:
    python src/predict.py

Prediction from CSV:
    python src/predict.py --input sample_input.csv
"""

from pathlib import Path
import argparse

import joblib
import pandas as pd


# ============================================================
# 1. PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "random_forest_model.joblib"
FEATURE_PATH = BASE_DIR / "models" / "feature_names.joblib"


# ============================================================
# 2. LOAD TRAINED MODEL
# ============================================================

model = joblib.load(MODEL_PATH)

feature_names = joblib.load(FEATURE_PATH)


# ============================================================
# 3. PREDICTION FUNCTION
# ============================================================

def predict_patient(patient_data):
    """
    Predict the breast cancer class for one patient.

    Parameters:
        patient_data: Dictionary containing feature values.

    Returns:
        prediction_label: Malignant or Benign
        confidence: Prediction probability
    """

    input_data = pd.DataFrame([patient_data])

    # Keep exactly the same feature order used during training.
    input_data = input_data[feature_names]

    prediction = int(model.predict(input_data)[0])

    probabilities = model.predict_proba(input_data)[0]

    # Target mapping:
    # 0 = Malignant
    # 1 = Benign

    if prediction == 0:
        prediction_label = "Malignant"
    else:
        prediction_label = "Benign"

    confidence = probabilities[prediction]

    return prediction_label, confidence


# ============================================================
# 4. INTERACTIVE PREDICTION
# ============================================================

def interactive_prediction():

    print("\n" + "=" * 70)
    print("BREAST CANCER PREDICTION")
    print("=" * 70)

    print("\nEnter the values for the 30 features.\n")

    patient_data = {}

    for feature in feature_names:

        while True:

            try:

                value = float(
                    input(f"{feature}: ")
                )

                patient_data[feature] = value

                break

            except ValueError:

                print(
                    "Please enter a valid numeric value."
                )

    prediction_label, confidence = predict_patient(
        patient_data
    )

    print("\n" + "-" * 70)
    print(f"Prediction : {prediction_label}")
    print(f"Confidence : {confidence:.2%}")
    print("-" * 70)


# ============================================================
# 5. CSV PREDICTION
# ============================================================

def csv_prediction(input_path):

    input_data = pd.read_csv(input_path)

    # Check whether all required features are present.
    missing_features = [
        feature
        for feature in feature_names
        if feature not in input_data.columns
    ]

    if missing_features:

        raise ValueError(
            "The input CSV is missing the following features:\n"
            + "\n".join(missing_features)
        )

    # Keep exactly the same feature order used during training.
    input_features = input_data[feature_names]

    predictions = model.predict(
        input_features
    )

    probabilities = model.predict_proba(
        input_features
    )

    results = pd.DataFrame(
        {
            "prediction": [
                "Malignant" if prediction == 0 else "Benign"
                for prediction in predictions
            ],
            "confidence": [
                probabilities[index][prediction]
                for index, prediction in enumerate(predictions)
            ],
        }
    )

    print("\n" + "=" * 70)
    print("PREDICTION RESULTS")
    print("=" * 70)

    results["confidence"] = results["confidence"].map(
        lambda value: f"{value:.2%}"
    )

    print(
        results.to_string(index=False)
    )


# ============================================================
# 6. MAIN FUNCTION
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Predict breast cancer class "
            "using the trained Random Forest model."
        )
    )

    parser.add_argument(
        "--input",
        type=str,
        help=(
            "Path to a CSV file containing "
            "patient feature values."
        ),
    )

    args = parser.parse_args()

    if args.input:

        csv_prediction(args.input)

    else:

        interactive_prediction()


# ============================================================
# 7. PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()