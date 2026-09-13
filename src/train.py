"""
Breast Cancer Classification using Random Forest

This script:
1. Loads the dataset.
2. Separates features and target.
3. Splits the data into training and testing sets.
4. Trains a Random Forest classifier.
5. Makes predictions.
6. Evaluates the model.
7. Saves the trained model.
8. Saves feature names for future predictions.
"""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split


# ============================================================
# 1. PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "breast_cancer.csv"
MODEL_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

MODEL_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)


# ============================================================
# 2. LOAD DATASET
# ============================================================

df = pd.read_csv(DATA_PATH)

print("=" * 70)
print("BREAST CANCER CLASSIFICATION - RANDOM FOREST")
print("=" * 70)

print(f"\nDataset shape: {df.shape}")


# ============================================================
# 3. SEPARATE FEATURES AND TARGET
# ============================================================

TARGET_COLUMN = "target"

X = df.drop(columns=[TARGET_COLUMN])
y = df[TARGET_COLUMN]

print(f"Number of features: {X.shape[1]}")


# ============================================================
# 4. TRAIN-TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

print(f"\nTraining samples: {X_train.shape[0]}")
print(f"Testing samples: {X_test.shape[0]}")


# ============================================================
# 5. CREATE RANDOM FOREST MODEL
# ============================================================

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1,
)


# ============================================================
# 6. TRAIN MODEL
# ============================================================

print("\nTraining Random Forest model...")

model.fit(X_train, y_train)

print("Training completed successfully.")


# ============================================================
# 7. MAKE PREDICTIONS
# ============================================================

y_pred = model.predict(X_test)


# ============================================================
# 8. CALCULATE ACCURACY
# ============================================================

accuracy = accuracy_score(
    y_test,
    y_pred,
)


# ============================================================
# 9. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    y_pred,
)


# ============================================================
# 10. CLASSIFICATION REPORT
# ============================================================

report = classification_report(
    y_test,
    y_pred,
    target_names=[
        "Malignant",
        "Benign",
    ],
)


# ============================================================
# 11. DISPLAY MODEL RESULTS
# ============================================================

print("\n" + "=" * 70)
print("MODEL EVALUATION")
print("=" * 70)

print(
    f"\nAccuracy: {accuracy:.4f}"
)

print(
    f"Accuracy Percentage: {accuracy * 100:.2f}%"
)

print("\nConfusion Matrix:")

print(cm)

print("\nClassification Report:")

print(report)


# ============================================================
# 12. SAVE CONFUSION MATRIX
# ============================================================

fig, ax = plt.subplots(
    figsize=(7, 6)
)

ax.imshow(cm)

ax.set_title(
    "Random Forest Confusion Matrix"
)

ax.set_xlabel(
    "Predicted Label"
)

ax.set_ylabel(
    "Actual Label"
)

ax.set_xticks(
    [0, 1],
    ["Malignant", "Benign"],
)

ax.set_yticks(
    [0, 1],
    ["Malignant", "Benign"],
)

for i in range(cm.shape[0]):

    for j in range(cm.shape[1]):

        ax.text(
            j,
            i,
            cm[i, j],
            ha="center",
            va="center",
        )

fig.tight_layout()

confusion_matrix_path = (
    RESULTS_DIR / "confusion_matrix.png"
)

fig.savefig(
    confusion_matrix_path,
    dpi=150,
    bbox_inches="tight",
)

plt.close(fig)

print(
    f"\nConfusion matrix saved to:"
)

print(confusion_matrix_path)


# ============================================================
# 13. SAVE TRAINED MODEL
# ============================================================

model_path = (
    MODEL_DIR / "random_forest_model.joblib"
)

joblib.dump(
    model,
    model_path,
)

print(
    f"\nModel saved to:"
)

print(model_path)


# ============================================================
# 14. SAVE FEATURE NAMES
# ============================================================

feature_names_path = (
    MODEL_DIR / "feature_names.joblib"
)

joblib.dump(
    X.columns.tolist(),
    feature_names_path,
)

print(
    f"\nFeature names saved to:"
)

print(feature_names_path)


# ============================================================
# 15. COMPLETION MESSAGE
# ============================================================

print("\n" + "=" * 70)
print("MODEL TRAINING COMPLETED SUCCESSFULLY")
print("=" * 70)