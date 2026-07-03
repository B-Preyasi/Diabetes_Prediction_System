# Import pandas for data handling
import pandas as pd

# Import matplotlib for plotting graphs
import matplotlib.pyplot as plt

# Import seaborn for beautiful statistical graphs
import seaborn as sns

df = pd.read_csv("data/cleaned_diabetes.csv")
print(df.shape)
print(df.head())
print(df.describe())

plt.figure(figsize=(6,4))

sns.countplot(x="Outcome", data=df)

plt.title("Diabetes Distribution")

plt.show()

plt.figure(figsize=(10,8))

sns.heatmap(
    df.corr(),
    annot=True,
    cmap="coolwarm"
)

plt.title("Correlation Heatmap")

plt.show()

df.hist(
    figsize=(12,10),
    bins=20
)

plt.show()

plt.figure(figsize=(8,5))

sns.boxplot(
    x=df["Glucose"]
)

plt.title("Glucose Boxplot")

plt.show()

sns.pairplot(
    df,
    hue="Outcome"
)

plt.show()

plt.figure(figsize=(8,5))

sns.histplot(
    df["Glucose"],
    kde=True
)

plt.title("Glucose Distribution")

plt.show()

plt.figure(figsize=(8,5))

sns.boxplot(
    x="Outcome",
    y="Glucose",
    data=df
)

plt.show()

sns.boxplot(
    x="Outcome",
    y="BMI",
    data=df
)

plt.savefig("glucose_distribution.png")