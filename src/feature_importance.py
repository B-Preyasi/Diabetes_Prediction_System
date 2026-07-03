# ==========================================================
# Feature Importance Analysis
# AI-Powered Diabetes Prediction System
# ==========================================================

# Import required libraries
import joblib
import pandas as pd
import matplotlib.pyplot as plt

# Load trained Random Forest model
model = joblib.load("models/best_random_forest.pkl")

# Load cleaned dataset
df = pd.read_csv("data/cleaned_diabetes.csv")

# Get feature names
feature_names = df.drop("Outcome", axis=1).columns

# Get feature importance scores
importance = model.feature_importances_

# Create DataFrame
feature_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance
})

# Sort features
feature_df = feature_df.sort_values(
    by="Importance",
    ascending=False
)

# Display values
print(feature_df)

# Create figure
plt.figure(figsize=(10,6))

# Create horizontal bar chart
plt.barh(
    feature_df["Feature"],
    feature_df["Importance"]
)

# Reverse order so largest appears at top
plt.gca().invert_yaxis()

# Titles
plt.title("Feature Importance")
plt.xlabel("Importance Score")
plt.ylabel("Features")

# Save graph
plt.savefig(
    "feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

# Show graph
plt.show()