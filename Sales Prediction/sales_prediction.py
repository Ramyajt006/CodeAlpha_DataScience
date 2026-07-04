import pandas as pd
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

# Read dataset
df = pd.read_csv("Advertising.csv")

# First 5 rows
print("\nFirst 5 Rows:")
print(df.head())

# Shape
print("\nShape:")
print(df.shape)

# Columns
print("\nColumns:")
print(df.columns)

# Information
print("\nDataset Info:")
print(df.info())

# Statistics
print("\nStatistics:")
print(df.describe())

# Missing Values
print("\nMissing Values:")
print(df.isnull().sum())

# -----------------------------
# DATA VISUALIZATION
# -----------------------------

# Scatter Plot (TV vs Sales)
plt.figure(figsize=(8,6))
sns.scatterplot(x="TV", y="Sales", data=df)

plt.title("TV Advertising vs Sales")
plt.savefig("tv_vs_sales.png")
plt.close()

print("TV vs Sales graph saved!")

# Histogram
df.hist(figsize=(10,8))

plt.suptitle("Advertising Dataset Histogram")

plt.savefig("histogram.png")

plt.close()

print("Histogram saved!")

# Correlation Heatmap
plt.figure(figsize=(8,6))

sns.heatmap(df.drop(columns=["Unnamed: 0"]).corr(),
            annot=True,
            cmap="Blues")

plt.title("Correlation Heatmap")

plt.savefig("correlation_heatmap.png")

plt.close()

print("Heatmap saved!")

sns.pairplot(df.drop(columns=["Unnamed: 0"]))

plt.savefig("pairplot.png")

plt.close()

print("Pair Plot saved!")

# -----------------------------
# MACHINE LEARNING
# -----------------------------

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Input features
X = df.drop(columns=["Unnamed: 0", "Sales"])

# Target variable
y = df["Sales"]

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Create Linear Regression model
model = LinearRegression()

# Train the model
model.fit(X_train, y_train)

print("\nModel trained successfully!")

# Make Predictions
y_pred = model.predict(X_test)

print("\nPredicted Sales:")
print(y_pred[:10])   # Display first 10 predictions

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation")
print("-------------------------")
print(f"Mean Absolute Error : {mae:.2f}")
print(f"Mean Squared Error  : {mse:.2f}")
print(f"R2 Score            : {r2:.2f}")

# Compare Actual vs Predicted
comparison = pd.DataFrame({
    "Actual Sales": y_test.values,
    "Predicted Sales": y_pred
})

print("\nActual vs Predicted Sales")
print(comparison.head(10))

# Actual vs Predicted Graph
plt.figure(figsize=(8,6))

plt.scatter(y_test, y_pred)

plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Actual vs Predicted Sales")

plt.savefig("actual_vs_predicted.png")

plt.close()

print("Actual vs Predicted graph saved!")