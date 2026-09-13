"""
Exploratory Data Analysis (EDA)
Breast Cancer Classification using Random Forest

This script performs:

1. Dataset shape and preview
2. Data type inspection
3. Statistical summary
4. Missing-value analysis
5. Duplicate-value analysis
6. Target distribution analysis
7. Feature distribution analysis
8. Outlier analysis using IQR
9. Correlation analysis
10. Feature-target relationship analysis

All generated results and plots are saved inside the results/ directory.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


# ============================================================
# 1. PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "breast_cancer.csv"
RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(exist_ok=True)


# ============================================================
# 2. LOAD DATASET
# ============================================================

df = pd.read_csv(DATA_PATH)

print("=" * 70)
print("EXPLORATORY DATA ANALYSIS - BREAST CANCER DATASET")
print("=" * 70)


# ============================================================
# 3. DATASET SHAPE
# ============================================================

print("\n" + "=" * 70)
print("1. DATASET SHAPE")
print("=" * 70)

print(f"Rows    : {df.shape[0]}")
print(f"Columns : {df.shape[1]}")


# ============================================================
# 4. FIRST FIVE ROWS
# ============================================================

print("\n" + "=" * 70)
print("2. FIRST FIVE ROWS")
print("=" * 70)

print(df.head())


# ============================================================
# 5. DATA TYPES
# ============================================================

print("\n" + "=" * 70)
print("3. DATA TYPES")
print("=" * 70)

print(df.dtypes)


# ============================================================
# 6. STATISTICAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("4. STATISTICAL SUMMARY")
print("=" * 70)

print(df.describe().T)


# ============================================================
# 7. MISSING VALUE ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("5. MISSING VALUE ANALYSIS")
print("=" * 70)

missing_values = df.isnull().sum()

print(missing_values)

total_missing = missing_values.sum()

print(f"\nTotal missing values: {total_missing}")

if total_missing == 0:
    print("Result: No missing values found.")
else:
    print("Result: Missing values are present.")


# ============================================================
# 8. DUPLICATE VALUE ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("6. DUPLICATE VALUE ANALYSIS")
print("=" * 70)

duplicate_count = df.duplicated().sum()

print(f"Number of duplicate rows: {duplicate_count}")

if duplicate_count == 0:
    print("Result: No duplicate rows found.")
else:
    print("Result: Duplicate rows are present.")


# ============================================================
# 9. TARGET DISTRIBUTION
# ============================================================

TARGET_COLUMN = "target"

print("\n" + "=" * 70)
print("7. TARGET DISTRIBUTION")
print("=" * 70)

target_counts = df[TARGET_COLUMN].value_counts().sort_index()

print(target_counts)

print("\nTarget meaning:")
print("0 = Malignant")
print("1 = Benign")


# Calculate target percentages

target_percentages = (
    df[TARGET_COLUMN]
    .value_counts(normalize=True)
    .sort_index()
    * 100
)

print("\nTarget percentages:")

for target, percentage in target_percentages.items():

    if target == 0:
        label = "Malignant"
    else:
        label = "Benign"

    print(f"{label}: {percentage:.2f}%")


# ============================================================
# 10. TARGET DISTRIBUTION PLOT
# ============================================================

labels = ["Malignant", "Benign"]

values = [
    target_counts.get(0, 0),
    target_counts.get(1, 0),
]

fig, ax = plt.subplots(figsize=(7, 5))

ax.bar(labels, values)

ax.set_title("Target Class Distribution")
ax.set_xlabel("Cancer Class")
ax.set_ylabel("Number of Samples")

for index, value in enumerate(values):

    ax.text(
        index,
        value,
        str(value),
        ha="center",
        va="bottom",
    )

fig.tight_layout()

fig.savefig(
    RESULTS_DIR / "target_distribution.png",
    dpi=150,
    bbox_inches="tight",
)

plt.close(fig)


# ============================================================
# 11. FEATURE IDENTIFICATION
# ============================================================

feature_columns = [
    column
    for column in df.columns
    if column != TARGET_COLUMN
]

print("\n" + "=" * 70)
print("8. FEATURE INFORMATION")
print("=" * 70)

print(f"Number of features: {len(feature_columns)}")

print("\nFeature names:")

for index, feature in enumerate(feature_columns, start=1):

    print(f"{index}. {feature}")


# ============================================================
# 12. FEATURE DISTRIBUTION ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("9. FEATURE DISTRIBUTION ANALYSIS")
print("=" * 70)

print("Generating feature distribution plots...")

for feature in feature_columns:

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.hist(
        df[feature],
        bins=30,
    )

    ax.set_title(
        f"Distribution of {feature}"
    )

    ax.set_xlabel(feature)
    ax.set_ylabel("Frequency")

    fig.tight_layout()

    safe_name = feature.replace(" ", "_")

    fig.savefig(
        RESULTS_DIR / f"distribution_{safe_name}.png",
        dpi=120,
        bbox_inches="tight",
    )

    plt.close(fig)

print("Feature distribution plots generated successfully.")


# ============================================================
# 13. OUTLIER ANALYSIS USING IQR
# ============================================================

print("\n" + "=" * 70)
print("10. OUTLIER ANALYSIS")
print("=" * 70)

print("Outliers are identified using the IQR method.")
print("Outliers are not removed automatically.")

outlier_summary = []

for feature in feature_columns:

    Q1 = df[feature].quantile(0.25)

    Q3 = df[feature].quantile(0.75)

    IQR = Q3 - Q1

    lower_bound = Q1 - (1.5 * IQR)

    upper_bound = Q3 + (1.5 * IQR)

    outliers = df[
        (df[feature] < lower_bound)
        | (df[feature] > upper_bound)
    ]

    outlier_count = len(outliers)

    outlier_percentage = (
        outlier_count / len(df)
    ) * 100

    outlier_summary.append(
        {
            "feature": feature,
            "outlier_count": outlier_count,
            "outlier_percentage": outlier_percentage,
        }
    )


outlier_df = pd.DataFrame(outlier_summary)

print(
    outlier_df.to_string(index=False)
)


# Save outlier analysis

outlier_df.to_csv(
    RESULTS_DIR / "outlier_analysis.csv",
    index=False,
)


# ============================================================
# 14. BOXPLOT
# ============================================================

print("\nGenerating boxplot...")

fig, ax = plt.subplots(
    figsize=(16, 8)
)

ax.boxplot(
    [df[feature] for feature in feature_columns],
    tick_labels=feature_columns,
)

ax.set_title(
    "Feature Outlier Analysis"
)

ax.set_xlabel("Features")
ax.set_ylabel("Feature Values")

plt.xticks(rotation=90)

fig.tight_layout()

fig.savefig(
    RESULTS_DIR / "boxplots.png",
    dpi=150,
    bbox_inches="tight",
)

plt.close(fig)

print("Boxplot generated successfully.")


# ============================================================
# 15. CORRELATION ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("11. CORRELATION ANALYSIS")
print("=" * 70)

correlation_matrix = df.corr(
    numeric_only=True
)

print("\nCorrelation with target:")

target_correlation = (
    correlation_matrix[TARGET_COLUMN]
    .drop(TARGET_COLUMN)
    .sort_values(
        key=abs,
        ascending=False,
    )
)

print(target_correlation)


# Save target correlation

target_correlation.to_csv(
    RESULTS_DIR / "target_correlation.csv",
    header=["correlation"],
)


# ============================================================
# 16. CORRELATION MATRIX PLOT
# ============================================================

print("\nGenerating correlation matrix...")

fig, ax = plt.subplots(
    figsize=(16, 13)
)

image = ax.imshow(
    correlation_matrix,
    aspect="auto",
)

ax.set_title(
    "Feature Correlation Matrix"
)

ax.set_xticks(
    range(
        len(correlation_matrix.columns)
    )
)

ax.set_yticks(
    range(
        len(correlation_matrix.columns)
    )
)

ax.set_xticklabels(
    correlation_matrix.columns,
    rotation=90,
)

ax.set_yticklabels(
    correlation_matrix.columns
)

fig.colorbar(
    image,
    ax=ax,
)

fig.tight_layout()

fig.savefig(
    RESULTS_DIR / "correlation_matrix.png",
    dpi=150,
    bbox_inches="tight",
)

plt.close(fig)

print("Correlation matrix generated successfully.")


# ============================================================
# 17. FEATURE-TARGET RELATIONSHIP
# ============================================================

print("\n" + "=" * 70)
print("12. FEATURE-TARGET RELATIONSHIP")
print("=" * 70)

target_means = (
    df.groupby(TARGET_COLUMN)[feature_columns]
    .mean()
    .T
)

target_means.columns = [
    "Malignant",
    "Benign",
]

print(
    "\nAverage feature values by target class:"
)

print(target_means)


# Save feature-target relationship

target_means.to_csv(
    RESULTS_DIR / "feature_target_means.csv"
)


# ============================================================
# 18. FINAL EDA SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("EDA SUMMARY")
print("=" * 70)

print(
    f"Dataset size       : "
    f"{df.shape[0]} rows × {df.shape[1]} columns"
)

print(
    f"Number of features : "
    f"{len(feature_columns)}"
)

print(
    f"Missing values     : "
    f"{df.isnull().sum().sum()}"
)

print(
    f"Duplicate rows     : "
    f"{df.duplicated().sum()}"
)

print(
    f"Malignant cases    : "
    f"{target_counts.get(0, 0)}"
)

print(
    f"Benign cases       : "
    f"{target_counts.get(1, 0)}"
)

print("\nEDA completed successfully.")

print(
    "\nAll EDA results saved inside:"
)

print(RESULTS_DIR)