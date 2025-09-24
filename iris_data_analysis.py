# Task 1: Load and Explore the Dataset

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# --- Load Dataset ---
try:
    iris = load_iris(as_frame=True)
    df = iris.frame  # DataFrame version of the Iris dataset
    print("Dataset successfully loaded!\n")
except FileNotFoundError:
    print("Error: Dataset file not found.")
except Exception as e:
    print(f"An error occurred: {e}")

# Display first few rows
print("First 5 rows of the dataset:")
print(df.head(), "\n")

# Check structure and missing values
print("Dataset Info:")
print(df.info(), "\n")

print("Missing values per column:")
print(df.isnull().sum(), "\n")


# --------------------------------------------------------------
# Task 2: Basic Data Analysis
# Basic statistics
print("Basic Statistics:")
print(df.describe(), "\n")

# Grouping by species and computing mean of numerical columns
grouped = df.groupby("target").mean()
print("Mean values grouped by species:\n")
print(grouped, "\n")

# Mapping target numbers to species names
df["species"] = df["target"].map(dict(zip(range(3), iris.target_names)))

print("Dataset with species column added:")
print(df.head(), "\n")

# --------------------------------------------------------------
# Task 3: Data Visualization

# 1. Line chart (not time-series, but we can plot index vs sepal length as a trend)
plt.figure(figsize=(8, 5))
plt.plot(df.index, df["sepal length (cm)"], label="Sepal Length", color="blue")
plt.title("Trend of Sepal Length Across Samples")
plt.xlabel("Sample Index")
plt.ylabel("Sepal Length (cm)")
plt.legend()
plt.show()

# 2. Bar chart: average petal length per species
plt.figure(figsize=(8, 5))
sns.barplot(x="species", y="petal length (cm)", data=df, ci=None, palette="Set2")
plt.title("Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Average Petal Length (cm)")
plt.show()

# 3. Histogram: distribution of sepal width
plt.figure(figsize=(8, 5))
plt.hist(df["sepal width (cm)"], bins=20, color="purple", alpha=0.7)
plt.title("Distribution of Sepal Width")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.show()

# 4. Scatter plot: sepal length vs petal length
plt.figure(figsize=(8, 5))
sns.scatterplot(x="sepal length (cm)", y="petal length (cm)", hue="species", data=df, palette="Set1")
plt.title("Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.show()