# =====================================================
# predict.py
# Purpose: Predict diabetes for one new patient
# =====================================================

import numpy as np
import joblib

# Load saved model and scaler
model = joblib.load("models/best_random_forest.pkl")
scaler = joblib.load("models/scaler.pkl")

# Example patient data
# Order must be same as dataset columns:
# Pregnancies, Glucose, BloodPressure, SkinThickness,
# Insulin, BMI, DiabetesPedigreeFunction, Age

patient_data = np.array([[2, 150, 80, 30, 120, 32.5, 0.6, 35]])

# Scale patient data
patient_scaled = scaler.transform(patient_data)

# Predict class
prediction = model.predict(patient_scaled)

# Predict probability
probability = model.predict_proba(patient_scaled)

# Show result
if prediction[0] == 1:
    print("Prediction: Diabetic")
else:
    print("Prediction: Not Diabetic")

print("Diabetes Risk Probability:", probability[0][1])