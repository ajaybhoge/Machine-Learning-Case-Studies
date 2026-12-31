"""
Industrial Breast Cancer Classification Pipeline
-------------------------------------------------
This program uses the breast_cancer.csv file available in the
07-Breast-Cancer-Classification project folder.

Target values:
    0 = Malignant
    1 = Benign

The program demonstrates:
    1. Loading and preparing the dataset
    2. Handling missing feature values using SimpleImputer
    3. Building a Scikit-learn Pipeline
    4. Training a Random Forest classifier
    5. Evaluating the trained model
    6. Plotting the confusion matrix and feature importances
    7. Saving and loading the trained pipeline using Joblib

Note: This is an educational project, not a medical diagnostic tool.
"""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

#---------------------------------------------------
# File Paths
#---------------------------------------------------

# This file is inside the models folder.
# parent.parent points to the main project folder.
BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = BASE_DIR / "breast_cancer.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

MODEL_PATH = OUTPUT_DIR / "bc_rf_pipeline.joblib"
CONFUSION_MATRIX_PATH = OUTPUT_DIR / "confusion_matrix.png"
FEATURE_IMPORTANCE_PATH = OUTPUT_DIR / "feature_importances.png"

#---------------------------------------------------
# Dataset Details
#---------------------------------------------------

TARGET_HEADER = "target"

# The supplied CSV uses:
# 0 = Malignant
# 1 = Benign
TARGET_NAMES = ["Malignant", "Benign"]

#---------------------------------------------------
# Function name : read_data
# Description   : Read the dataset into a DataFrame
#---------------------------------------------------

def read_data(path):
    """Read the CSV dataset into a Pandas DataFrame."""

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            "Keep breast_cancer.csv in the main project folder."
        )

    dataset = pd.read_csv(path)
    return dataset


#---------------------------------------------------
# Function name : handle_missing_values
# Description   : Prepare feature and target columns
#---------------------------------------------------

def handle_missing_values(dataset):
    """
    Convert feature columns to numeric values.
    Missing feature values are handled by SimpleImputer
    inside the machine learning Pipeline.
    """

    dataset = dataset.copy()

    # Convert all feature columns to numeric values.
    feature_headers = [
        column for column in dataset.columns
        if column != TARGET_HEADER
    ]

    dataset[feature_headers] = dataset[feature_headers].apply(
        pd.to_numeric,
        errors="coerce"
    )

    # The target must be available for supervised learning.
    dataset[TARGET_HEADER] = pd.to_numeric(
        dataset[TARGET_HEADER],
        errors="coerce"
    )

    # Remove rows where the target value is missing.
    dataset = dataset.dropna(subset=[TARGET_HEADER])

    return dataset


#---------------------------------------------------
# Function name : split_dataset
# Description   : Split the dataset into training and testing sets
#---------------------------------------------------

def split_dataset(dataset, train_percentage, feature_headers,
                  target_header, random_state=42):
    """Split the dataset while preserving class proportions."""

    train_x, test_x, train_y, test_y = train_test_split(
        dataset[feature_headers],
        dataset[target_header].astype(int),
        train_size=train_percentage,
        random_state=random_state,
        stratify=dataset[target_header]
    )

    return train_x, test_x, train_y, test_y


#---------------------------------------------------
# Function name : dataset_statistics
# Description   : Display basic dataset statistics
#---------------------------------------------------

def dataset_statistics(dataset):
    """Display dataset shape, sample records and statistics."""

    print("\nDataset Shape : ", dataset.shape)

    print("\nFirst Five Records : ")
    print(dataset.head())

    print("\nDataset Statistics : ")
    print(dataset.describe())


#---------------------------------------------------
# Function name : build_pipeline
# Description   : Build the preprocessing and model Pipeline
#---------------------------------------------------

def build_pipeline():
    """
    Step 1: SimpleImputer replaces missing feature values with median.
    Step 2: RandomForestClassifier performs classification.
    """

    pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("rf", RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            n_jobs=-1
        ))
    ])

    return pipe


#---------------------------------------------------
# Function name : train_pipeline
# Description   : Train the complete Pipeline
#---------------------------------------------------

def train_pipeline(pipeline, X_train, y_train):
    """Fit the preprocessing and classification pipeline."""

    pipeline.fit(X_train, y_train)
    return pipeline


#---------------------------------------------------
# Function name : save_model
# Description   : Save the trained model using Joblib
#---------------------------------------------------

def save_model(model, path=MODEL_PATH):
    """Save the complete trained Pipeline to a Joblib file."""

    path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, path)

    print("\nModel saved to : ", path)


#---------------------------------------------------
# Function name : load_model
# Description   : Load the saved model
#---------------------------------------------------

def load_model(path=MODEL_PATH):
    """Load and return the saved Pipeline."""

    if not path.exists():
        raise FileNotFoundError(f"Saved model not found: {path}")

    model = joblib.load(path)

    print("\nModel loaded from : ", path)

    return model


#---------------------------------------------------
# Function name : plot_confusion_matrix_matshow
# Description   : Display and save the Confusion Matrix
#---------------------------------------------------

def plot_confusion_matrix_matshow(y_true, y_pred,
                                  title="Confusion Matrix"):
    """Plot and save the confusion matrix."""

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    fig, ax = plt.subplots(figsize=(6, 5))

    cax = ax.matshow(cm)
    fig.colorbar(cax)

    for (i, j), value in np.ndenumerate(cm):
        ax.text(j, i, str(value), ha="center", va="center")

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(TARGET_NAMES)
    ax.set_yticklabels(TARGET_NAMES)

    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)

    plt.tight_layout()
    plt.savefig(CONFUSION_MATRIX_PATH, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)

    print("Confusion Matrix Image Saved : ", CONFUSION_MATRIX_PATH)


#---------------------------------------------------
# Function name : plot_feature_importances
# Description   : Display and save feature importances
#---------------------------------------------------

def plot_feature_importances(model, feature_names,
                             title="Feature Importances (Random Forest)"):
    """Plot feature importances from the Random Forest Pipeline step."""

    if hasattr(model, "named_steps") and "rf" in model.named_steps:
        rf_model = model.named_steps["rf"]
        importances = rf_model.feature_importances_
    else:
        print("Feature importances not available for this model.")
        return

    indices = np.argsort(importances)[::-1]

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.bar(
        range(len(importances)),
        importances[indices]
    )

    ax.set_xticks(range(len(importances)))
    ax.set_xticklabels(
        [feature_names[i] for i in indices],
        rotation=75,
        ha="right"
    )

    ax.set_ylabel("Importance")
    ax.set_title(title)

    plt.tight_layout()
    plt.savefig(FEATURE_IMPORTANCE_PATH, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)

    print("Feature Importance Image Saved : ", FEATURE_IMPORTANCE_PATH)


#---------------------------------------------------
# Function name : main
# Description   : Main function from where execution starts
#---------------------------------------------------

def main():

    # Create the outputs folder if it does not exist.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Step 1 : Load the dataset.
    dataset = read_data(INPUT_PATH)

    # Step 2 : Display basic dataset information.
    dataset_statistics(dataset)

    # Step 3 : Separate feature columns and target column.
    if TARGET_HEADER not in dataset.columns:
        raise ValueError(
            f"Target column '{TARGET_HEADER}' was not found in the dataset."
        )

    feature_headers = [
        column for column in dataset.columns
        if column != TARGET_HEADER
    ]

    if not feature_headers:
        raise ValueError("No input feature columns were found.")

    # Step 4 : Handle missing and non-numeric values.
    dataset = handle_missing_values(dataset)

    # Step 5 : Split the dataset into training and testing sets.
    train_x, test_x, train_y, test_y = split_dataset(
        dataset,
        0.8,
        feature_headers,
        TARGET_HEADER
    )

    print("\nTrain_x Shape :: ", train_x.shape)
    print("Train_y Shape :: ", train_y.shape)
    print("Test_x Shape :: ", test_x.shape)
    print("Test_y Shape :: ", test_y.shape)

    # Step 6 : Build and train the Pipeline.
    pipeline = build_pipeline()

    trained_model = train_pipeline(
        pipeline,
        train_x,
        train_y
    )

    print("\nTrained Pipeline :: ", trained_model)

    # Step 7 : Generate predictions.
    predictions = trained_model.predict(test_x)

    # Step 8 : Evaluate the model.
    train_predictions = trained_model.predict(train_x)

    print("\nTrain Accuracy :: ",
          accuracy_score(train_y, train_predictions))

    print("Test Accuracy :: ",
          accuracy_score(test_y, predictions))

    print("\nClassification Report : ")
    print(classification_report(
        test_y,
        predictions,
        labels=[0, 1],
        target_names=TARGET_NAMES,
        zero_division=0
    ))

    print("Confusion Matrix : ")
    print(confusion_matrix(test_y, predictions, labels=[0, 1]))

    # Step 9 : Display and save visualizations.
    plot_feature_importances(
        trained_model,
        feature_headers
    )

    plot_confusion_matrix_matshow(
        test_y,
        predictions
    )

    # Step 10 : Save the trained Pipeline.
    save_model(trained_model, MODEL_PATH)

    # Step 11 : Load the saved Pipeline and test one sample.
    loaded_model = load_model(MODEL_PATH)

    sample = test_x.iloc[[0]]

    loaded_prediction = loaded_model.predict(sample)

    predicted_class = TARGET_NAMES[int(loaded_prediction[0])]

    print("\nLoaded Model Prediction for First Test Sample : ",
          loaded_prediction[0])

    print("Predicted Diagnosis Class : ", predicted_class)


#---------------------------------------------------
# Application Starter
#---------------------------------------------------

if __name__ == "__main__":
    main()
