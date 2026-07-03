# =====================================================
# model_training.py
# Purpose: Train multiple ML models and save the best one
# =====================================================

import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Load cleaned dataset
df = pd.read_csv("data/cleaned_diabetes.csv")

# Separate input features and target column
X = df.drop("Outcome", axis=1)
y = df["Outcome"]

# Split data into train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scale the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Create models
models = {
    "Logistic Regression": LogisticRegression(random_state=42),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
    "KNN": KNeighborsClassifier(),
    "SVM": SVC(random_state=42)
}

best_model = None
best_model_name = ""
best_accuracy = 0

results = []

# Train and evaluate each model
for name, model in models.items():
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = model
        best_model_name = name

# Show comparison table
results_df = pd.DataFrame(results)
print("\nModel Comparison:")
print(results_df.sort_values(by="Accuracy", ascending=False))

# Create models folder if not exists
os.makedirs("models", exist_ok=True)

# Save best model and scaler
joblib.dump(best_model, "models/diabetes_model.pkl")
joblib.dump(scaler, "models/scaler.pkl")

print("\nBest Model:", best_model_name)
print("Best Accuracy:", best_accuracy)
print("Model and scaler saved successfully!")