# Import pandas and numpy library
import pandas as pd
import numpy as np

# Read the dataset
df = pd.read_csv("data/diabetes.csv")

# Display first 5 rows
print(df.head())

# Display dataset shape
print(df.shape)

# Display column names
print(df.columns)

# Display data types
print(df.dtypes)

# Check missing values in every column
print(df.isnull().sum())

print((df == 0).sum())
columns = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]

df[columns] = df[columns].replace(0, np.nan)
print(df.isnull().sum())

for column in columns:
    df[column] = df[column].fillna(df[column].median())

print(df.duplicated().sum())
df = df.drop_duplicates()
df.to_csv("cleaned_diabetes.csv", index=False)