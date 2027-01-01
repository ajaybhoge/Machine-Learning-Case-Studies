"""
Question 1:
Customer Loan Approval Using Voting Classification.

A bank wants to automate its loan approval process using Machine Learning.

Input Features:
    Age, Income, CreditScore, ExistingLoan,
    EmploymentExperience, LoanAmount

Target:
    LoanApproved (0 -> Loan Rejected, 1 -> Loan Approved)

The program trains and evaluates:
    1. Logistic Regression
    2. Decision Tree Classifier
    3. K-Nearest Neighbors (KNN)
    4. Hard Voting Classifier
    5. Soft Voting Classifier

The individual classifiers are combined using VotingClassifier to
compare their predictions with the individual model results.
"""

import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import accuracy_score


# Build the dataset path relative to this Python file.
# This allows the program to run from the project root directory
# without depending on the terminal's current working directory.
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_DIR / "Customer_Loan_Approval.csv"


def LoadDataset(FileName):
    """Load the CSV dataset and display its basic information."""

    # Read the customer loan approval data.
    df = pd.read_csv(FileName)

    print("Shape:", df.shape)
    print(df.head().to_string())

    return df


def CheckMissingValues(DataFrame):
    """Display the number of missing values in each column."""

    print("\nMissing values:\n", DataFrame.isnull().sum())


def SplitData(DataFrame, TargetColumn):
    """Separate features and target, then create train-test datasets."""

    # Check that the requested target column exists in the dataset.
    if TargetColumn not in DataFrame.columns:
        raise ValueError(f"Target column '{TargetColumn}' was not found.")

    # Separate input features (X) from the output target (y).
    X = DataFrame.drop(TargetColumn, axis=1)
    y = DataFrame[TargetColumn]

    print("\nFeatures:", list(X.columns))

    # This implementation expects the supplied dataset to have no
    # missing values and numeric input features.
    if X.isnull().any().any() or y.isnull().any():
        raise ValueError(
            "The dataset contains missing values. Handle them before training."
        )

    if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in X.dtypes):
        raise ValueError("All input features must be numeric.")

    # Split the data into 70% training and 30% testing sets.
    # Stratification preserves the target-class proportions in both sets.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.3,
        random_state=42,
        stratify=y
    )

    print(f"Train: {X_train.shape}, Test: {X_test.shape}")

    return X_train, X_test, y_train, y_test


def TrainModels(X_train, y_train):
    """Train the three individual classification algorithms."""

    # Logistic Regression is trained with an increased iteration limit
    # to give the optimization process more iterations to converge.
    lr = LogisticRegression(max_iter=1000)
    lr.fit(X_train, y_train)

    # Decision Tree learns decision rules from the training data.
    dt = DecisionTreeClassifier(random_state=42)
    dt.fit(X_train, y_train)

    # KNN predicts a class based on the five nearest training samples.
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(X_train, y_train)

    return lr, dt, knn


def EvaluateModel(Model, X_test, y_test):
    """Predict the test labels and return the model's accuracy."""

    predictions = Model.predict(X_test)
    return accuracy_score(y_test, predictions)


def BuildVotingClassifier(Estimators, X_train, y_train, VotingType):
    """Build and train a Hard or Soft Voting Classifier."""

    # Hard voting uses the majority class predicted by the estimators.
    # Soft voting averages predicted class probabilities and selects
    # the class with the highest average probability.
    voting = VotingClassifier(
        estimators=Estimators,
        voting=VotingType
    )

    # VotingClassifier clones and fits the supplied estimators on
    # the training data as part of its own training process.
    voting.fit(X_train, y_train)

    return voting


def DisplayComparison(Results):
    """Display the accuracy comparison of all evaluated models."""

    print("\nComparison:")
    print(pd.DataFrame(Results).to_string(index=False))


def main():
    """Run the complete Customer Loan Approval classification workflow."""

    print("----- Customer Loan Approval using Voting Classification -----")

    # Step 1: Load the dataset and inspect its records.
    df = LoadDataset(DATASET_PATH)

    # Step 2: Check whether any columns contain missing values.
    CheckMissingValues(df)

    # Step 3: Separate features and target, then split the dataset.
    X_train, X_test, y_train, y_test = SplitData(df, "LoanApproved")

    # Step 4: Train Logistic Regression, Decision Tree and KNN.
    lr, dt, knn = TrainModels(X_train, y_train)

    # Step 5: Evaluate each individual model on the test dataset.
    acc_lr = EvaluateModel(lr, X_test, y_test)
    acc_dt = EvaluateModel(dt, X_test, y_test)
    acc_knn = EvaluateModel(knn, X_test, y_test)

    print(f"\nLogistic Regression accuracy: {acc_lr:.4f}")
    print(f"Decision Tree accuracy:       {acc_dt:.4f}")
    print(f"KNN accuracy:                 {acc_knn:.4f}")

    # Step 6: Define the estimators used by both voting classifiers.
    estimators = [
        ("lr", lr),
        ("dt", dt),
        ("knn", knn)
    ]

    # Step 7: Train and evaluate the Hard Voting Classifier.
    hard_vote = BuildVotingClassifier(
        estimators, X_train, y_train, "hard"
    )
    acc_hard = EvaluateModel(hard_vote, X_test, y_test)
    print(f"Hard Voting accuracy:         {acc_hard:.4f}")

    # Step 8: Train and evaluate the Soft Voting Classifier.
    soft_vote = BuildVotingClassifier(
        estimators, X_train, y_train, "soft"
    )
    acc_soft = EvaluateModel(soft_vote, X_test, y_test)
    print(f"Soft Voting accuracy:         {acc_soft:.4f}")

    # Step 9: Collect all accuracy values for comparison.
    results = {
        "Model": [
            "Logistic Regression",
            "Decision Tree",
            "KNN",
            "Hard Voting",
            "Soft Voting"
        ],
        "Accuracy": [
            acc_lr,
            acc_dt,
            acc_knn,
            acc_hard,
            acc_soft
        ]
    }

    DisplayComparison(results)

    # Step 10: Identify the model with the highest test accuracy.
    best_model_index = results["Accuracy"].index(max(results["Accuracy"]))
    best_model = results["Model"][best_model_index]

    print(
        f"\nConclusion: {best_model} performed best with accuracy "
        f"{max(results['Accuracy']):.4f}."
    )


if __name__ == "__main__":
    main()
