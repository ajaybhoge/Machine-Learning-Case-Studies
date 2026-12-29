"""
Advertisement Sales Prediction using Linear Regression.

This function-based implementation separates the workflow into reusable
functions for data loading, exploratory data analysis, data splitting,
model training, evaluation, and prediction.

The program also saves EDA visualizations in the outputs/ directory.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


FEATURES = ["TV", "radio", "newspaper"]
TARGET = "sales"
OUTPUT_DIR = "outputs"


def LoadDataset(FileName):
    """Load the CSV dataset and remove any exported index column."""
    df = pd.read_csv(FileName)

    # CSV files saved from a DataFrame may contain an extra index column.
    unwanted_columns = [column for column in df.columns
                        if column.startswith("Unnamed:")]
    if unwanted_columns:
        df = df.drop(columns=unwanted_columns)

    return df


def DoEDA(DataFrame):
    """Display basic dataset information and save EDA visualizations."""
    print("\nFirst five records:")
    print(DataFrame.head())

    print("\nDataset information:")
    DataFrame.info()

    print("\nStatistical summary:")
    print(DataFrame.describe())

    print("\nCorrelation with sales:")
    print(DataFrame.corr(numeric_only=True)[TARGET])

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Scatter plots show the relationship between each advertising channel
    # and the target variable (sales).
    plt.figure(figsize=(15, 4))

    for i, column in enumerate(FEATURES, 1):
        plt.subplot(1, 3, i)
        plt.scatter(DataFrame[column], DataFrame[TARGET])
        plt.xlabel(column)
        plt.ylabel(TARGET)
        plt.title(f"{column} vs sales")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "advertising_scatter.png"),
                dpi=300, bbox_inches="tight")
    plt.close()

    # Correlation heatmap provides a visual summary of pairwise correlations.
    correlation = DataFrame[FEATURES + [TARGET]].corr(numeric_only=True)

    plt.figure(figsize=(6, 5))
    plt.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)
    plt.xticks(range(len(correlation.columns)), correlation.columns,
               rotation=45, ha="right")
    plt.yticks(range(len(correlation.index)), correlation.index)
    plt.colorbar()
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "advertising_corr.png"),
                dpi=300, bbox_inches="tight")
    plt.close()

    print(f"\nEDA visualizations saved in '{OUTPUT_DIR}/'.")


def SplitData(DataFrame):
    """Separate features and target, then create an 80:20 train-test split."""
    X = DataFrame[FEATURES]
    y = DataFrame[TARGET]

    return train_test_split(X, y, test_size=0.2, random_state=42)


def TrainModel(XTrain, YTrain):
    """Create and train the Linear Regression model."""
    model = LinearRegression()
    model.fit(XTrain, YTrain)
    return model


def EvaluateModel(Model, XTest, YTest):
    """Predict test-set sales and return R2, MSE, and RMSE metrics."""
    y_pred = Model.predict(XTest)

    r2 = r2_score(YTest, y_pred)
    mse = mean_squared_error(YTest, y_pred)
    rmse = np.sqrt(mse)

    return y_pred, r2, mse, rmse


def PredictSales(Model, TV, Radio, Newspaper):
    """Predict sales for a new set of TV, radio, and newspaper budgets."""
    new_data = pd.DataFrame(
        [[TV, Radio, Newspaper]],
        columns=FEATURES
    )

    return Model.predict(new_data)[0]


def main():
    """Execute the complete function-based prediction workflow."""
    print("Advertisement Sales Prediction Using Linear Regression")

    # Load data and perform exploratory data analysis.
    df = LoadDataset("Advertisement.csv")
    DoEDA(df)

    # Split the dataset and train the regression model.
    x_train, x_test, y_train, y_test = SplitData(df)
    model = TrainModel(x_train, y_train)

    # Evaluate model performance on the test dataset.
    y_pred, r2, mse, rmse = EvaluateModel(model, x_test, y_test)

    # Predict sales for the sample advertising budgets.
    pred_sales = PredictSales(model, TV=150, Radio=30, Newspaper=25)

    # Build the mathematical equation learned by Linear Regression.
    coefficients = model.coef_
    intercept = model.intercept_
    equation = (
        f"sales = {coefficients[0]:.4f} * TV + "
        f"{coefficients[1]:.4f} * radio + "
        f"{coefficients[2]:.4f} * newspaper + "
        f"{intercept:.4f}"
    )

    print("\nModel Equation:")
    print(equation)

    print("\nModel Coefficients:")
    for feature, coefficient in zip(FEATURES, coefficients):
        print(f"{feature}: {coefficient:.4f}")

    print(f"Intercept: {intercept:.4f}")

    print("\nModel Evaluation:")
    print(f"R2 Score : {r2:.4f}")
    print(f"MSE      : {mse:.4f}")
    print(f"RMSE     : {rmse:.4f}")

    print("\nSample Prediction:")
    print("TV = 150, Radio = 30, Newspaper = 25")
    print(f"Predicted Sales: {pred_sales:.4f}")

    print("\nVisualizations:")
    print(f"- {OUTPUT_DIR}/advertising_scatter.png")
    print(f"- {OUTPUT_DIR}/advertising_corr.png")


if __name__ == "__main__":
    main()
