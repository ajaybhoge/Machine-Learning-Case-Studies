"""
Fraudulent Transaction Detection
-------------------------------
This module loads the transaction dataset, separates the input features
from the target column, splits the data, trains a classifier, and evaluates
its predictions.

Target:
    0 -> Normal Transaction
    1 -> Fraudulent Transaction
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


# Resolve the dataset relative to this project, not the terminal's
# current working directory.
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_DIR / "Fraudulent_Transaction_Detection.csv"


def LoadDataset(FileName):
    """Load the CSV file and separate features (X) from target (y)."""
    FilePath = Path(FileName)

    if not FilePath.is_absolute():
        FilePath = PROJECT_DIR / FilePath

    if not FilePath.exists():
        raise FileNotFoundError(
            f"Dataset not found: {FilePath}\n"
            "Place Fraudulent_Transaction_Detection.csv in the project root."
        )

    df = pd.read_csv(FilePath)

    if df.empty:
        raise ValueError("The dataset is empty.")

    if "Fraud" not in df.columns:
        raise ValueError("The dataset must contain a 'Fraud' target column.")

    if df["Fraud"].isna().any():
        raise ValueError("The 'Fraud' target column contains missing values.")

    X = df.drop("Fraud", axis=1)
    y = df["Fraud"]

    if X.empty or X.shape[1] == 0:
        raise ValueError("The dataset does not contain any input features.")

    if not set(y.unique()).issubset({0, 1}):
        raise ValueError("The 'Fraud' target must contain only 0 and 1.")

    if y.nunique() != 2:
        raise ValueError("Both target classes (0 and 1) must be present.")

    if X.isna().any().any():
        raise ValueError(
            "Input features contain missing values. Clean the dataset before training."
        )

    if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in X.dtypes):
        raise ValueError("All input features must be numeric.")

    return X, y


def SplitData(X, y):
    """Split data into 70% training and 30% testing sets."""
    return train_test_split(
        X,
        y,
        test_size=0.3,
        random_state=42,
        stratify=y,
    )


def EvaluateModel(Model, X_test, y_test, ModelName):
    """Print standard classification metrics and the confusion matrix."""
    y_pred = Model.predict(X_test)

    print("\n" + "=" * 65)
    print(ModelName)
    print("=" * 65)
    print("Accuracy :", round(accuracy_score(y_test, y_pred), 4))
    print(
        "Precision:",
        round(precision_score(y_test, y_pred, zero_division=0), 4),
    )
    print(
        "Recall   :",
        round(recall_score(y_test, y_pred, zero_division=0), 4),
    )
    print("F1 Score :", round(f1_score(y_test, y_pred, zero_division=0), 4))
    print("Confusion Matrix (Actual rows x Predicted columns):")
    print(confusion_matrix(y_test, y_pred, labels=[0, 1]))
    print("=" * 65)


from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import VotingClassifier


def TrainVotingClassifier(X_train, y_train):
    """
    Train a hard Voting Classifier combining:
    Logistic Regression, Decision Tree, and K-Nearest Neighbors.

    Scaling is applied to Logistic Regression and KNN through pipelines.
    """
    model = VotingClassifier(
        estimators=[
            (
                "lr",
                make_pipeline(
                    StandardScaler(),
                    LogisticRegression(max_iter=1000),
                ),
            ),
            ("dt", DecisionTreeClassifier(random_state=42)),
            (
                "knn",
                make_pipeline(
                    StandardScaler(),
                    KNeighborsClassifier(),
                ),
            ),
        ],
        voting="hard",
    )
    model.fit(X_train, y_train)
    return model


def main():
    print("----- Fraudulent Transaction Detection -----")

    # Load the dataset and prepare training/testing data.
    X, y = LoadDataset(DATASET_PATH)
    X_train, X_test, y_train, y_test = SplitData(X, y)

    # Train and evaluate the Hard Voting model.
    model = TrainVotingClassifier(X_train, y_train)
    EvaluateModel(
        model,
        X_test,
        y_test,
        "Voting Classifier (Logistic Regression + Decision Tree + KNN, hard voting)",
    )


if __name__ == "__main__":
    main()
