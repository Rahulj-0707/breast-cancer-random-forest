
"""
Breast Cancer Detection - Streamlit Frontend
Model: Random Forest Classifier

Run:
streamlit run streamlit_app.py
"""

import streamlit as st
import pandas as pd
import joblib
from pathlib import Path


# =====================================================
# 1. PROJECT PATHS
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "random_forest_model.joblib"
FEATURE_PATH = BASE_DIR / "models" / "feature_names.joblib"

DATA_PATH = BASE_DIR / "data" / "breast_cancer.csv"
SAMPLE_PATH = BASE_DIR / "data" / "sample_input.csv"

RESULTS_DIR = BASE_DIR / "results"


# =====================================================
# 2. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Breast Cancer Detection",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# 3. CUSTOM CSS
# =====================================================

st.markdown("""
<style>

.stApp {
    background-color: #f6f8fb;
}

[data-testid="stSidebar"] {
    background-color: #102a43;
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.hero {
    padding: 25px;
    border-radius: 15px;
    color: white;
    background: linear-gradient(115deg, #123b5d, #087e8b);
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
}

.hero p {
    color: #e5f4f5;
}

div[data-testid="stMetric"] {
    background-color: white;
    padding: 15px;
    border-radius: 12px;
    border: 1px solid #e4eaf0;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 4. LOAD TRAINED MODEL
# =====================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model not found. Run python src/train.py first."
        )

    if not FEATURE_PATH.exists():
        raise FileNotFoundError(
            "Feature names not found. Run python src/train.py first."
        )

    model = joblib.load(MODEL_PATH)
    feature_names = joblib.load(FEATURE_PATH)

    return model, feature_names


try:
    model, feature_names = load_model()

except Exception as e:
    st.error(str(e))
    st.stop()


# =====================================================
# 5. SIDEBAR NAVIGATION
# =====================================================

st.sidebar.title("🩺 BreastCare AI")

st.sidebar.write("Breast Cancer Detection System")

st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Single Prediction",
        "Batch Prediction",
        "Model Insights"
    ]
)

st.sidebar.divider()

st.sidebar.caption(
    "Machine Learning Project | Random Forest"
)


# =====================================================
# 6. HEADER FUNCTION
# =====================================================

def show_header(title, subtitle):

    st.markdown(
        f"""
        <div class="hero">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True
    )


# =====================================================
# 7. PREDICTION FUNCTION
# =====================================================

def predict_dataframe(input_df):

    # Check missing columns
    missing = [
        col for col in feature_names
        if col not in input_df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing features: {missing}"
        )

    # Select features in training order
    X = input_df[feature_names].copy()

    # Convert values to numeric
    for col in feature_names:
        X[col] = pd.to_numeric(
            X[col], errors="coerce"
        )

    if X.isnull().any().any():
        raise ValueError(
            "Please provide valid numeric values for all features."
        )

    # Model prediction
    predictions = model.predict(X)

    probabilities = model.predict_proba(X)

    classes = list(model.classes_)

    # Project mapping:
    # 0 = Malignant
    # 1 = Benign

    labels = [
        "Malignant" if int(p) == 0 else "Benign"
        for p in predictions
    ]

    confidence = [
        float(probabilities[i][classes.index(predictions[i])])
        for i in range(len(predictions))
    ]

    malignant_prob = [
        float(row[classes.index(0)])
        for row in probabilities
    ]

    benign_prob = [
        float(row[classes.index(1)])
        for row in probabilities
    ]

    return pd.DataFrame({
        "Prediction": labels,
        "Confidence": confidence,
        "Malignant Probability": malignant_prob,
        "Benign Probability": benign_prob
    })


# =====================================================
# 8. OVERVIEW PAGE
# =====================================================

if page == "Overview":

    show_header(
        "Breast Cancer Detection",
        "AI-powered Breast Cancer Classification using Machine Learning"
    )

    st.write("""
    Welcome to the Breast Cancer Detection System.

    This application uses a trained Random Forest Classification
    model to predict whether a breast tumor is Benign or Malignant
    based on 30 numerical diagnostic features.
    """)

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Machine Learning Model",
        "Random Forest"
    )

    col2.metric(
        "Input Features",
        "30"
    )

    col3.metric(
        "Dataset Records",
        "569"
    )

    st.divider()

    st.subheader("How It Works")

    c1, c2, c3, c4 = st.columns(4)

    c1.info("1. Enter Patient Data")

    c2.info("2. Process Features")

    c3.info("3. Run ML Model")

    c4.info("4. Display Prediction")

    st.divider()

    st.subheader("Prediction Classes")

    col1, col2 = st.columns(2)

    with col1:
        st.success("BENIGN (Class 1)")

    with col2:
        st.error("MALIGNANT (Class 0)")

    with st.expander("View all 30 input features"):
        st.write(feature_names)

    st.warning(
        "This application is for educational purposes only. "
        "It should not be used as a substitute for medical diagnosis."
    )


# =====================================================
# 9. SINGLE PREDICTION PAGE
# =====================================================

elif page == "Single Prediction":

    show_header(
        "Single Patient Prediction",
        "Enter diagnostic measurements to predict the result."
    )

    st.info(
        "Enter all 30 numerical features using the same units "
        "and measurement format as the training dataset."
    )

    # Load sample values if available
    sample_values = {}

    if SAMPLE_PATH.exists():

        try:
            sample_df = pd.read_csv(SAMPLE_PATH)

            if not sample_df.empty:
                sample_values = sample_df.iloc[0].to_dict()

        except Exception:
            sample_values = {}

    mean_features = [
        f for f in feature_names
        if f.startswith("mean ")
    ]

    error_features = [
        f for f in feature_names
        if f.endswith("error")
    ]

    worst_features = [
        f for f in feature_names
        if f.startswith("worst ")
    ]

    entered = {}

    with st.form("prediction_form"):

        groups = [
            ("Mean Features", mean_features),
            ("Standard Error Features", error_features),
            ("Worst Features", worst_features)
        ]

        for group_name, features in groups:

            with st.expander(
                group_name,
                expanded=(group_name == "Mean Features")
            ):

                cols = st.columns(3)

                for i, feature in enumerate(features):

                    default_value = float(
                        sample_values.get(feature, 0.0)
                    )

                    with cols[i % 3]:

                        entered[feature] = st.number_input(
                            feature.title(),
                            min_value=0.0,
                            value=default_value,
                            step=0.001,
                            format="%.5f",
                            key=f"input_{feature}"
                        )

        submit = st.form_submit_button(
            "🔍 Predict Result",
            type="primary",
            use_container_width=True
        )

    if submit:

        try:

            input_df = pd.DataFrame(
                [entered],
                columns=feature_names
            )

            result = predict_dataframe(input_df).iloc[0]

            st.divider()

            st.subheader("Prediction Result")

            col1, col2 = st.columns(2)

            with col1:

                if result["Prediction"] == "Benign":

                    st.success("Prediction: BENIGN")

                else:

                    st.error("Prediction: MALIGNANT")

                st.metric(
                    "Prediction Confidence",
                    f"{result['Confidence']:.2%}"
                )

            with col2:

                st.write("Class Probabilities")

                st.progress(
                    float(result["Benign Probability"]),
                    text=f"Benign: {result['Benign Probability']:.2%}"
                )

                st.progress(
                    float(result["Malignant Probability"]),
                    text=f"Malignant: {result['Malignant Probability']:.2%}"
                )

            st.caption(
                "Model confidence is not clinical certainty. "
                "Consult a qualified healthcare professional."
            )

        except Exception as e:

            st.error(f"Prediction Error: {e}")


# =====================================================
# 10. BATCH PREDICTION PAGE
# =====================================================

elif page == "Batch Prediction":

    show_header(
        "Batch Prediction",
        "Upload a CSV file to predict multiple records."
    )

    st.write("""
    Upload a CSV file containing all 30 numerical feature columns.
    You can classify multiple records at once.
    """)

    uploaded_file = st.file_uploader(
        "Upload CSV File",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            df = pd.read_csv(uploaded_file)

            st.subheader("Uploaded Dataset")

            st.dataframe(
                df.head(10),
                use_container_width=True
            )

            missing = [
                col for col in feature_names
                if col not in df.columns
            ]

            if missing:

                st.error(
                    f"Missing columns: {missing}"
                )

            else:

                if st.button(
                    "Run Batch Prediction",
                    type="primary"
                ):

                    results = predict_dataframe(df)

                    output = pd.concat(
                        [
                            df.reset_index(drop=True),
                            results.reset_index(drop=True)
                        ],
                        axis=1
                    )

                    st.subheader("Prediction Results")

                    st.dataframe(
                        output,
                        use_container_width=True
                    )

                    total = len(output)

                    benign = (
                        output["Prediction"] == "Benign"
                    ).sum()

                    malignant = total - benign

                    col1, col2, col3 = st.columns(3)

                    col1.metric(
                        "Total Records",
                        total
                    )

                    col2.metric(
                        "Benign",
                        int(benign)
                    )

                    col3.metric(
                        "Malignant",
                        int(malignant)
                    )

                    csv = output.to_csv(
                        index=False
                    ).encode("utf-8")

                    st.download_button(
                        "⬇️ Download Results",
                        data=csv,
                        file_name="breast_cancer_predictions.csv",
                        mime="text/csv",
                        use_container_width=True
                    )

        except Exception as e:

            st.error(
                f"Error processing CSV: {e}"
            )

    if SAMPLE_PATH.exists():

        with st.expander("Download Sample CSV"):

            st.download_button(
                "Download sample_input.csv",
                data=SAMPLE_PATH.read_bytes(),
                file_name="sample_input.csv",
                mime="text/csv"
            )


# =====================================================
# 11. MODEL INSIGHTS PAGE
# =====================================================

elif page == "Model Insights":

    show_header(
        "Model Insights",
        "Visualize the model evaluation and dataset analysis."
    )

    confusion_path = (
        RESULTS_DIR / "confusion_matrix.png"
    )

    correlation_path = (
        RESULTS_DIR / "correlation_matrix.png"
    )

    target_path = (
        RESULTS_DIR / "target_distribution.png"
    )

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Confusion Matrix")

        if confusion_path.exists():

            st.image(
                str(confusion_path),
                use_container_width=True
            )

        else:

            st.info(
                "Confusion matrix image not found."
            )

    with col2:

        st.subheader("Target Distribution")

        if target_path.exists():

            st.image(
                str(target_path),
                use_container_width=True
            )

        else:

            st.info(
                "Target distribution image not found."
            )

    st.divider()

    st.subheader("Correlation Matrix")

    if correlation_path.exists():

        st.image(
            str(correlation_path),
            use_container_width=True
        )

    else:

        st.info(
            "Correlation matrix image not found."
        )


# =====================================================
# 12. FOOTER
# =====================================================

st.sidebar.divider()

st.sidebar.caption(
    "Breast Cancer Detection | ML Project"
)
