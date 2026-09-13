# Breast Cancer Detection using Random Forest

## Project Overview

This project uses a Machine Learning classification model to predict whether a breast tumor is **Malignant** or **Benign**.

A **Random Forest Classifier** is used to train the model on numerical features extracted from breast cancer diagnostic data.

The project includes:

- Exploratory Data Analysis (EDA)
- Data validation
- Train-test splitting
- Random Forest model training
- Model evaluation
- Confusion matrix visualization
- Model saving
- Prediction on new patient data

---

## Dataset

The dataset contains **569 records** and **31 columns**.

It contains:

- **30 numerical features**
- **1 target column**

### Target Mapping

| Target | Meaning |
|---|---|
| 0 | Malignant |
| 1 | Benign |

### Dataset Distribution

| Class | Number of Samples | Percentage |
|---|---:|---:|
| Malignant | 212 | 37.26% |
| Benign | 357 | 62.74% |

The dataset contains no missing values and no duplicate rows.

---

## Features

The model uses 30 numerical features related to characteristics of the cell nuclei.

Examples include:

- Mean radius
- Mean texture
- Mean perimeter
- Mean area
- Mean smoothness
- Mean compactness
- Mean concavity
- Mean concave points
- Mean symmetry
- Mean fractal dimension
- Radius error
- Texture error
- Perimeter error
- Area error
- Worst radius
- Worst texture
- Worst perimeter
- Worst area
- Worst smoothness
- Worst compactness
- Worst concavity
- Worst concave points
- Worst symmetry
- Worst fractal dimension

---

## Exploratory Data Analysis

EDA was performed before model training.

The analysis included:

1. Dataset shape
2. First few rows
3. Data types
4. Statistical summary
5. Missing-value analysis
6. Duplicate-value analysis
7. Target distribution
8. Feature distributions
9. Outlier analysis
10. Correlation analysis
11. Feature-target relationship

### EDA Findings

- Dataset contains 569 rows and 31 columns.
- There are 30 input features.
- All input features are numerical.
- No missing values were found.
- No duplicate rows were found.
- The target contains 212 malignant and 357 benign cases.
- Outliers were identified using the IQR method.
- Outliers were retained because they may represent genuine observations and Random Forest is relatively robust to outliers.
- Several features show strong relationships with the target variable.

EDA outputs are stored in the `results/` directory.

---

## Machine Learning Workflow

The complete workflow is:

```text
Dataset
   ↓
Exploratory Data Analysis
   ↓
Data Validation
   ↓
Separate Features and Target
   ↓
Train-Test Split
   ↓
Random Forest Classifier
   ↓
Model Training
   ↓
Prediction
   ↓
Model Evaluation
   ↓
Save Trained Model