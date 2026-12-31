"""
California Housing Prediction
-----------------------------
This program trains and evaluates a regression model using the
California Housing dataset.

Dataset:
    california_housing.csv

Target column:
    target

Evaluation metrics:
    Mean Squared Error (MSE)
    R-squared (R2) Score
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import BaggingRegressor
from sklearn.metrics import mean_squared_error, r2_score


#---------------------------------------------------
# Step 1 : Load the Data
#---------------------------------------------------

# Build the dataset path relative to this Python file.
# This allows the program to run from any working directory.
DATASET_PATH = Path(__file__).resolve().parents[1] / "california_housing.csv"

if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATASET_PATH}\n"
        "Keep california_housing.csv in the project root directory."
    )

df = pd.read_csv(DATASET_PATH)

# Check that the target column is available before separating the data.
if "target" not in df.columns:
    raise ValueError("The dataset must contain a 'target' column.")

if df.empty:
    raise ValueError("The dataset is empty. Please check california_housing.csv.")

print("Shape of Dataset : ", df.shape)
print("First few records : ")
print(df.head())


#---------------------------------------------------
# Step 2 : Separate Features and Labels
#---------------------------------------------------

# X contains the input features.
# Y contains the value that the model must predict.
X = df.drop("target", axis=1)
Y = df["target"]

print("Shape of X : ", X.shape)
print("Shape of Y : ", Y.shape)


#---------------------------------------------------
# Step 3 : Split Dataset for Training and Testing
#---------------------------------------------------

# Use 80% of the data for training and 20% for testing.
# random_state=42 makes the split reproducible.
X_train, X_test, Y_train, Y_test = train_test_split(
    X,
    Y,
    test_size=0.2,
    random_state=42
)

#---------------------------------------------------
# Step 4.1 : Create the Base model
#---------------------------------------------------

# Decision Tree is used as the base estimator for Bagging.
base_model = DecisionTreeRegressor(random_state=42)


#---------------------------------------------------
# Step 4.2 : Create the Bagging model
#---------------------------------------------------

# Bagging trains multiple estimators on different bootstrap samples
# and combines their predictions.
model = BaggingRegressor(
    estimator=base_model,
    n_estimators=10,
    random_state=42
)


#---------------------------------------------------
# Step 5 : Train the Model
#---------------------------------------------------

# Fit the model using the training data.
model = model.fit(X_train, Y_train)


#---------------------------------------------------
# Step 6 : Test the Model
#---------------------------------------------------

# Predict house values for the unseen test data.
Y_pred = model.predict(X_test)


#---------------------------------------------------
# Step 7 : Evaluate the Model
#---------------------------------------------------

# MSE measures the average squared prediction error.
# R2 indicates how well the model explains the variation in the target.
print("MSE : ", mean_squared_error(Y_test, Y_pred))
print("R2 : ", r2_score(Y_test, Y_pred))
