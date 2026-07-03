# =====================================================
# AI-Powered Diabetes Prediction System
# Professional Streamlit Dashboard
# =====================================================

# Import required libraries
import streamlit as st
import numpy as np
import pandas as pd
import joblib


# =====================================================
# Function: Load Custom CSS
# =====================================================
def load_css():
    """Load external CSS file for custom styling."""
    try:
        with open("assets/style.css") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
    except FileNotFoundError:
        st.warning("CSS file not found. App will run with default styling.")


# =====================================================
# Function: Create Downloadable Report
# =====================================================
def create_report(
    pregnancies, glucose, bp, skin, insulin, bmi, dpf, age,
    prediction_text, confidence, risk_level
):
    """Create a text-based prediction report."""

    report = f"""
AI-Powered Diabetes Prediction Report

Patient Details
----------------
Pregnancies: {pregnancies}
Glucose: {glucose}
Blood Pressure: {bp}
Skin Thickness: {skin}
Insulin: {insulin}
BMI: {bmi}
Diabetes Pedigree Function: {dpf}
Age: {age}

Prediction Result
-----------------
Prediction: {prediction_text}
Confidence: {confidence:.2f}%
Risk Level: {risk_level}

Medical Note
------------
This result is generated using a Machine Learning model.
It should not be considered a final medical diagnosis.
Please consult a qualified doctor for professional medical advice.
"""
    return report


# =====================================================
# Function: Get Health Recommendations
# =====================================================
def get_recommendations(prediction):
    """Return health recommendations based on prediction."""

    if prediction == 1:
        return """
        - Consult a doctor for medical confirmation.
        - Monitor blood glucose regularly.
        - Reduce sugary food and drinks.
        - Exercise at least 30 minutes daily.
        - Maintain a healthy BMI.
        - Follow a balanced diet.
        """
    else:
        return """
        - Continue maintaining a healthy lifestyle.
        - Eat balanced meals.
        - Exercise regularly.
        - Stay hydrated.
        - Go for regular health checkups.
        - Keep monitoring your BMI and glucose levels.
        """


# =====================================================
# Page Configuration
# =====================================================
st.set_page_config(
    page_title="AI-Powered Diabetes Prediction",
    page_icon="🩺",
    layout="wide"
)

load_css()


# =====================================================
# Load Model and Scaler
# =====================================================
model = joblib.load("models/best_random_forest.pkl")
scaler = joblib.load("models/scaler.pkl")


# =====================================================
# Sidebar
# =====================================================
st.sidebar.title("🩺 AI Diabetes Predictor")
st.sidebar.markdown("---")

st.sidebar.write("### About this Tool")
st.sidebar.write("This AI assisstant analyzes health indicators to help screen for diabetes risk")

st.sidebar.markdown("---")

st.sidebar.write("### How to use")
st.sidebar.write("1.Enter your medical metrics in the main panel.")
st.sidebar.write("2.Click the **Predict:** button")
st.sidebar.write("3.Review the AI-generated assessment.")


# =====================================================
# Header Section
# =====================================================
st.title("🩺 AI-Powered Diabetes Prediction System")

st.markdown(
    """
    <div style='text-align: center; font-size: 18px; color: #34495e;'>
    A Machine Learning based healthcare application that predicts diabetes risk
    using patient medical parameters.
    </div>
    """,
    unsafe_allow_html=True
)

st.markdown("---")


# =====================================================
# Metric Cards
# =====================================================
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("🤖 Model", "Random Forest")

with col2:
    st.metric("📊 Dataset", "768 Records")

with col3:
    st.metric("🎯 Output", "0 / 1")

with col4:
    st.metric("🩺 Domain", "Healthcare")

st.markdown("---")


# =====================================================
# Tabs
# =====================================================
tab1, tab2, tab3 = st.tabs(
    ["🔍 Prediction", "📊 Feature Importance", "ℹ️ About Project"]
)


# =====================================================
# Tab 1: Prediction
# =====================================================
with tab1:

    st.header("👤 Patient Information")

    st.info("Enter patient medical details below to predict diabetes risk.")

    col1, col2 = st.columns(2)

    with col1:
        pregnancies = st.number_input(
            "Pregnancies",
            min_value=0,
            max_value=20,
            value=2,
            help="Number of times the patient has been pregnant."
        )

        glucose = st.number_input(
            "Glucose Level",
            min_value=1,
            max_value=300,
            value=120,
            help="Plasma glucose concentration."
        )

        skin = st.number_input(
            "Skin Thickness",
            min_value=1,
            max_value=100,
            value=20,
            help="Triceps skin fold thickness."
        )

        bmi = st.number_input(
            "BMI",
            min_value=1.0,
            max_value=70.0,
            value=25.0,
            help="Body Mass Index."
        )

    with col2:
        age = st.number_input(
            "Age",
            min_value=1,
            max_value=120,
            value=30,
            help="Age of the patient."
        )

        bp = st.number_input(
            "Blood Pressure",
            min_value=1,
            max_value=200,
            value=80,
            help="Diastolic blood pressure."
        )

        insulin = st.number_input(
            "Insulin",
            min_value=1,
            max_value=900,
            value=90,
            help="2-hour serum insulin."
        )

        dpf = st.number_input(
            "Diabetes Pedigree Function",
            min_value=0.0,
            max_value=3.0,
            value=0.5,
            help="Family history score related to diabetes."
        )

    st.markdown("---")

    predict = st.button("🔍 Predict Diabetes Risk")

    if predict:

        # Create input data in the same order used during training
        input_data = np.array([[
            pregnancies,
            glucose,
            bp,
            skin,
            insulin,
            bmi,
            dpf,
            age
        ]])

        # Scale the input using saved scaler
        input_scaled = scaler.transform(input_data)

        # Predict class
        prediction = model.predict(input_scaled)

        # Predict probability
        probability = model.predict_proba(input_scaled)

        # Probability of diabetes class
        confidence = probability[0][1] * 100

        st.markdown("---")
        st.header("🧾 Prediction Result")

        result_col1, result_col2, result_col3 = st.columns(3)

        if prediction[0] == 1:
            prediction_text = "High Probability of Diabetes"
            result_col1.error("🔴 Diabetic")
        else:
            prediction_text = "Low Probability of Diabetes"
            result_col1.success("🟢 Not Diabetic")

        result_col2.metric("Confidence", f"{confidence:.2f}%")

        if confidence < 40:
            risk_level = "Low Risk"
            result_col3.info("🟢 Low Risk")
        elif confidence < 70:
            risk_level = "Medium Risk"
            result_col3.warning("🟡 Medium Risk")
        else:
            risk_level = "High Risk"
            result_col3.error("🔴 High Risk")

        st.subheader("📈 Diabetes Risk Probability")
        st.progress(confidence / 100)

        st.subheader("📋 Health Recommendations")
        recommendations = get_recommendations(prediction[0])

        if prediction[0] == 1:
            st.warning(recommendations)
        else:
            st.success(recommendations)

        # Create downloadable report
        report = create_report(
            pregnancies,
            glucose,
            bp,
            skin,
            insulin,
            bmi,
            dpf,
            age,
            prediction_text,
            confidence,
            risk_level
        )

        st.download_button(
            label="📄 Download Prediction Report",
            data=report,
            file_name="diabetes_prediction_report.txt",
            mime="text/plain"
        )


# =====================================================
# Tab 2: Feature Importance
# =====================================================
with tab2:

    st.header("📊 Feature Importance Analysis")

    st.write(
        """
        Feature importance shows which medical parameters influenced the
        Random Forest model the most during prediction.
        """
    )

    feature_names = [
        "Pregnancies",
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI",
        "DiabetesPedigreeFunction",
        "Age"
    ]

    importance = model.feature_importances_

    feature_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importance
    }).sort_values(by="Importance", ascending=False)

    st.dataframe(feature_df, use_container_width=True)

    st.bar_chart(feature_df.set_index("Feature"))

    top_feature = feature_df.iloc[0]["Feature"]

    st.success(
        f"The most important feature for prediction is: **{top_feature}**"
    )


# =====================================================
# Tab 3: About Project
# =====================================================
with tab3:

    st.header("ℹ️ About This Project")

    st.write(
        """
        This project is an end-to-end Machine Learning application that predicts
        diabetes risk using the Pima Indians Diabetes dataset.
        """
    )

    st.subheader("Project Workflow")

    st.markdown(
        """
        1. Dataset Collection  
        2. Data Cleaning  
        3. Exploratory Data Analysis  
        4. Feature Scaling  
        5. Model Training  
        6. Model Evaluation  
        7. Hyperparameter Tuning  
        8. Streamlit Web App Development  
        """
    )

    st.subheader("Technologies Used")

    st.markdown(
        """
        - Python  
        - Pandas  
        - NumPy  
        - Scikit-Learn  
        - Streamlit  
        - Joblib  
        """
    )

    st.warning(
        """
        Disclaimer: This application is created for educational purposes.
        It is not a substitute for professional medical diagnosis.
        """
    )


# =====================================================
# Footer
# =====================================================
