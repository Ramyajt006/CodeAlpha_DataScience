# Import library
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

# Read the dataset
df = pd.read_csv("Iris.csv")

# Display first 5 rows
print("\nFirst 5 Rows:")
print(df.head())

# Number of rows and columns
print("\nShape of Dataset:")
print(df.shape)

# Column names
print("\nColumn Names:")
print(df.columns)

# Information about dataset
print("\nDataset Information:")
print(df.info())

# Statistical summary
print("\nStatistical Summary:")
print(df.describe())

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Scatter plot
sns.scatterplot(
    x="SepalLengthCm",
    y="SepalWidthCm",
    hue="Species",
    data=df
)

plt.title("Sepal Length vs Sepal Width")
plt.savefig("scatter_plot.png")
print("Scatter plot saved successfully!")

# Histogram of all numerical columns
df.hist(figsize=(10, 8))
plt.suptitle("Histogram of Iris Dataset")
plt.savefig("histogram.png")
plt.close()

print("Histogram saved successfully!")

sns.pairplot(df, hue="Species")
plt.savefig("pairplot.png")
plt.close()

print("Pair Plot saved successfully!")

plt.figure(figsize=(10, 6))

sns.boxplot(data=df.drop(columns=["Id", "Species"]))

plt.title("Box Plot of Iris Features")
plt.savefig("boxplot.png")
plt.close()

print("Box Plot saved successfully!")

# -----------------------------
# MACHINE LEARNING
# -----------------------------

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

# Input features
X = df.drop(["Id", "Species"], axis=1)

# Output (target)
y = df["Species"]

# Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Create Decision Tree model
model = DecisionTreeClassifier()

# Train the model
model.fit(X_train, y_train)

print("\nModel trained successfully!")

# Make predictions
y_pred = model.predict(X_test)

print("\nPredictions:")
print(y_pred)

from sklearn.metrics import accuracy_score

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy of the Model:")
print(f"{accuracy*100:.2f}%")

from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

from sklearn.metrics import classification_report

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

from sklearn.metrics import ConfusionMatrixDisplay

disp = ConfusionMatrixDisplay(confusion_matrix=cm)

disp.plot()

plt.title("Confusion Matrix")

plt.savefig("confusion_matrix.png")

plt.close()

print("Confusion Matrix image saved successfully!")