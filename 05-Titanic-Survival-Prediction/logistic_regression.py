"""
Titanic Survival Prediction using Logistic Regression.

This program:
1. Loads the Titanic dataset.
2. Preprocesses the passenger information.
3. Splits the dataset into training and testing sets.
4. Trains a Logistic Regression model.
5. Evaluates the model.
6. Saves the trained model using Joblib.
"""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split


# Resolve paths relative to this Python file, not the terminal's current folder.
BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "titanic_dataset.csv"
ARTIFACT_DIR = BASE_DIR / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "titanic_logistic_regression.pkl"


# ---------------------------------------------------------------------------
# Function Name : load_data
# Description   : Load the Titanic dataset from a CSV file.
# Input         : Dataset file path.
# Output        : Pandas DataFrame.
# ---------------------------------------------------------------------------
def load_data(filename):
    """Load and display a preview of the Titanic dataset."""
    if not Path(filename).is_file():
        raise FileNotFoundError(f"Dataset file not found: {filename}")

    dataframe = pd.read_csv(filename)

    print("\nDataset loaded successfully.")
    print("\nFirst five records:")
    print(dataframe.head())

    return dataframe


# ---------------------------------------------------------------------------
# Function Name : preprocess_data
# Description   : Remove unnecessary columns, handle missing values,
#                 and encode the Embarked categorical feature.
# Input         : Original DataFrame.
# Output        : Preprocessed DataFrame.
# ---------------------------------------------------------------------------
def preprocess_data(dataframe):
    """Prepare the dataset for Logistic Regression."""
    dataframe = dataframe.copy()

    # These columns are not used as model input features.
    dataframe.drop(
        columns=["Passengerid", "zero", "name"],
        errors="ignore",
        inplace=True,
    )

    # Fill missing numerical values with their respective medians.
    dataframe["Age"] = dataframe["Age"].fillna(dataframe["Age"].median())
    dataframe["Fare"] = dataframe["Fare"].fillna(dataframe["Fare"].median())

    # Fill missing Embarked values with the most frequent category.
    embarked_mode = dataframe["Embarked"].mode()
    if not embarked_mode.empty:
        dataframe["Embarked"] = dataframe["Embarked"].fillna(embarked_mode.iloc[0])

    # Convert Embarked categories into numeric indicator columns.
    # drop_first=True avoids retaining a redundant dummy column.
    dataframe = pd.get_dummies(
        dataframe,
        columns=["Embarked"],
        drop_first=True,
        dtype=int,
    )

    print("\nData preprocessing completed successfully.")
    print("\nPreprocessed dataset:")
    print(dataframe.head())

    return dataframe


# ---------------------------------------------------------------------------
# Function Name : split_data
# Description   : Separate input features and target, then create train/test
#                 subsets using an 80:20 split.
# Input         : Preprocessed DataFrame.
# Output        : X_train, X_test, y_train, y_test.
# ---------------------------------------------------------------------------
def split_data(dataframe):
    """Split the dataset into training and testing subsets."""
    if "Survived" not in dataframe.columns:
        raise ValueError("The target column 'Survived' is missing.")

    features = dataframe.drop(columns=["Survived"])
    target = dataframe["Survived"]

    X_train, X_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=42,
        stratify=target,
    )

    print("\nDataset splitting completed successfully.")
    print(f"Training records: {len(X_train)}")
    print(f"Testing records : {len(X_test)}")

    return X_train, X_test, y_train, y_test


# ---------------------------------------------------------------------------
# Function Name : train_model
# Description   : Train a Logistic Regression classifier.
# Input         : Training features and target values.
# Output        : Trained Logistic Regression model.
# ---------------------------------------------------------------------------
def train_model(X_train, y_train):
    """Create and train the Logistic Regression model."""
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    print("\nLogistic Regression model trained successfully.")
    return model


# ---------------------------------------------------------------------------
# Function Name : evaluate_model
# Description   : Evaluate the trained model using test data.
# Input         : Trained model, test features and test target values.
# Output        : Predicted target values.
# ---------------------------------------------------------------------------
def evaluate_model(model, X_test, y_test):
    """Display accuracy, confusion matrix and classification report."""
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    print(f"\nModel Accuracy: {accuracy:.4f}")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    return y_pred


# ---------------------------------------------------------------------------
# Function Name : preserve_model
# Description   : Save the trained model to a .pkl file using Joblib.
# Input         : Trained model and destination file path.
# Output        : None.
# ---------------------------------------------------------------------------
def preserve_model(model, filename):
    """Serialize and save the trained model."""
    Path(filename).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, filename)

    print(f"\nModel saved successfully at: {filename}")


# ---------------------------------------------------------------------------
# Function Name : main
# Description   : Execute the complete model training workflow.
# Input         : None.
# Output        : None.
# ---------------------------------------------------------------------------
def main():
    # Step 1: Load the dataset.
    dataframe = load_data(DATASET_PATH)

    # Step 2: Preprocess the passenger data.
    dataframe = preprocess_data(dataframe)

    # Step 3: Split the data into training and testing sets.
    X_train, X_test, y_train, y_test = split_data(dataframe)

    # Step 4: Train the Logistic Regression model.
    model = train_model(X_train, y_train)

    # Step 5: Evaluate model performance on unseen test data.
    evaluate_model(model, X_test, y_test)

    # Step 6: Save the trained model for future predictions.
    preserve_model(model, MODEL_PATH)


if __name__ == "__main__":
    main()
