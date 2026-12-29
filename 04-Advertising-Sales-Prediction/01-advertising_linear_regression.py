"""
Advertising Sales Prediction using Linear Regression.

This implementation follows a step-by-step approach:
1. Load and inspect the advertising dataset.
2. Remove an unnecessary index column, if present.
3. Check missing values and display descriptive statistics.
4. Examine feature correlations.
5. Separate input features and target variable.
6. Split the data into training and testing sets.
7. Train and evaluate a Linear Regression model.
8. Display the learned coefficients and intercept.
"""

import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


def MarvellousRegression(DataPath):
    """Train and evaluate a Linear Regression model using the given CSV file."""

    Border = "-" * 50

    # Step 1: Load the advertising dataset.
    print(Border)
    print("Step 1: Load the Data")
    print(Border)

    df = pd.read_csv(DataPath)
    print(df.head())

    # Step 2: Remove an automatically generated index column, if it exists.
    print("\n" + Border)
    print("Step 2: Remove Unwanted Columns")
    print(Border)

    unwanted_columns = [column for column in df.columns
                        if column.startswith("Unnamed:")]
    if unwanted_columns:
        df = df.drop(columns=unwanted_columns)

    print(df.head())

    # Step 3: Check the dataset for missing values.
    print("\n" + Border)
    print("Step 3: Check Missing Values")
    print(Border)
    print(df.isnull().sum())

    # Step 4: Display descriptive statistics for all numeric columns.
    print("\n" + Border)
    print("Step 4: Statistical Summary")
    print(Border)
    print(df.describe())

    # Step 5: Display the correlation matrix.
    print("\n" + Border)
    print("Step 5: Correlation")
    print(Border)
    print(df.corr(numeric_only=True))

    # Step 6: Select advertising budgets as independent variables (X)
    # and sales as the dependent/target variable (Y).
    print("\n" + Border)
    print("Step 6: Separate Independent and Dependent Variables")
    print(Border)

    X = df[["TV", "radio", "newspaper"]]
    Y = df["sales"]

    print("\nIndependent Variables:")
    print(X.head())
    print("\nDependent Variable:")
    print(Y.head())

    # Step 7: Split the data: 80% for training and 20% for testing.
    # random_state makes the split reproducible.
    print("\n" + Border)
    print("Step 7: Split the Dataset")
    print(Border)

    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=0.2, random_state=42
    )

    print("Training Data:", X_train.shape)
    print("Testing Data :", X_test.shape)

    # Step 8: Create and train the Linear Regression model.
    print("\n" + Border)
    print("Step 8: Create and Train the Model")
    print(Border)

    model = LinearRegression()
    model.fit(X_train, Y_train)
    print("Model trained successfully.")

    # Step 9: Generate predictions for the unseen test data.
    print("\n" + Border)
    print("Step 9: Test the Model")
    print(Border)

    Y_pred = model.predict(X_test)

    print("\nExpected Answers:")
    print(Y_test.head(3))
    print("\nPredicted Answers:")
    print(Y_pred[:3])

    # Step 10: Evaluate the regression model.
    # MSE and RMSE measure prediction error; R2 measures explained variance.
    print("\n" + Border)
    print("Step 10: Evaluate the Model")
    print(Border)

    MSE = mean_squared_error(Y_test, Y_pred)
    RMSE = np.sqrt(MSE)
    R2 = r2_score(Y_test, Y_pred)

    print(f"MSE  : {MSE:.4f}")
    print(f"RMSE : {RMSE:.4f}")
    print(f"R2   : {R2:.4f}")

    # Step 11: Display coefficients and intercept learned by the model.
    print("\n" + Border)
    print("Step 11: Display Coefficients")
    print(Border)

    for feature, coefficient in zip(X.columns, model.coef_):
        print(f"{feature} Coefficient: {coefficient:.4f}")

    print(f"Intercept: {model.intercept_:.4f}")

    return model


def main():
    """Run the step-by-step advertising sales prediction workflow."""
    MarvellousRegression("Advertisement.csv")


if __name__ == "__main__":
    main()
