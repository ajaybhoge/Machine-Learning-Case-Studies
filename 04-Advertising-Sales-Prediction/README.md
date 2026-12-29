# Advertising Sales Prediction

## Overview

This case study demonstrates the use of **Linear Regression** to analyze advertising expenditure and predict product sales.

The dataset contains advertising budgets allocated to three channels — TV, radio, and newspaper — along with the corresponding sales. The project explores the relationship between these advertising channels and sales, trains a regression model, evaluates its performance, and predicts sales for a new set of advertising budgets.

The case study includes two implementations of the same prediction workflow: a step-by-step implementation and a function-based implementation.

## Objective

- Understand the relationship between advertising expenditure and sales.
- Perform exploratory data analysis (EDA) on the dataset.
- Identify the independent variables and dependent variable.
- Split the dataset into training and testing sets.
- Implement and train a Linear Regression model.
- Evaluate model performance using regression metrics.
- Predict sales for new advertising budget values.
- Visualize feature relationships and correlations.

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn

## Dataset Information

**Dataset file:** `Advertisement.csv`

The dataset contains 200 records and the following columns:

| Column | Description |
| --- | --- |
| `TV` | Advertising expenditure on TV |
| `radio` | Advertising expenditure on radio |
| `newspaper` | Advertising expenditure on newspapers |
| `sales` | Sales value (target variable) |

The CSV also contains an `Unnamed: 0` index column, which is removed during data loading when present.

### Variables

- **Independent variables (X):** `TV`, `radio`, `newspaper`
- **Dependent variable (Y):** `sales`

## Algorithm Implemented

| No. | Algorithm | Implementation |
| --- | --- | --- |
| 1 | Linear Regression | `01-advertising_linear_regression.py` |
| 2 | Linear Regression (function-based workflow) | `02-advertisement_sales_prediction_function_based.py` |

**Note:** Both programs use the same Linear Regression algorithm. The second program is a modular, function-based implementation of the workflow; it is not a separate machine learning algorithm.

## Implementation Details

### 1. Step-by-Step Linear Regression

File: `01-advertising_linear_regression.py`

This implementation uses the `MarvellousRegression()` function and follows a clearly numbered workflow:

1. Load the dataset using Pandas.
2. Remove an unwanted index column, if present.
3. Check missing values.
4. Display descriptive statistics.
5. Display the correlation matrix.
6. Separate independent and dependent variables.
7. Split the dataset into training and testing sets.
8. Create and train the Linear Regression model.
9. Generate predictions for the test dataset.
10. Evaluate the model.
11. Display the model coefficients and intercept.

### 2. Function-Based Implementation

File: `02-advertisement_sales_prediction_function_based.py`

This implementation organizes the prediction workflow into reusable functions:

| Function | Responsibility |
| --- | --- |
| `LoadDataset()` | Loads the CSV file and removes an unwanted index column. |
| `DoEDA()` | Displays dataset information, descriptive statistics, correlations, and saves visualizations. |
| `SplitData()` | Separates features and target, then splits the dataset. |
| `TrainModel()` | Creates and trains the Linear Regression model. |
| `EvaluateModel()` | Generates predictions and calculates evaluation metrics. |
| `PredictSales()` | Predicts sales for new advertising budget values. |
| `main()` | Executes the complete workflow. |

The function-based implementation saves the EDA charts in the `outputs/` directory. PDF report generation is not included.

## Machine Learning Workflow

1. **Data Loading:** Read `Advertisement.csv` using Pandas.
2. **Data Cleaning:** Remove the extra index column when present and inspect missing values.
3. **Exploratory Data Analysis:** Review descriptive statistics and correlations; generate scatter plots and a correlation heatmap.
4. **Feature Selection:** Use TV, radio, and newspaper advertising expenditure as input features, with sales as the target.
5. **Train-Test Split:** Use 80% of the records for training and 20% for testing, with `random_state=42`.
6. **Model Training:** Train a Scikit-learn `LinearRegression` estimator.
7. **Model Evaluation:** Calculate R2 Score, Mean Squared Error, and Root Mean Squared Error.
8. **Prediction:** Estimate sales for TV = 150, radio = 30, and newspaper = 25.

## Model Evaluation

The model is evaluated using the following regression metrics:

| Metric | Description |
| --- | --- |
| R2 Score | Indicates how much of the variation in sales is explained by the model. |
| Mean Squared Error (MSE) | Measures the average squared difference between actual and predicted sales. |
| Root Mean Squared Error (RMSE) | Represents prediction error in the target variable's scale. |

The programs print the actual evaluation values when executed. Results are not hard-coded in this README.

## Visualizations

The function-based implementation generates the following charts:

### 1. Advertising Scatter Plots

File: `outputs/advertising_scatter.png`

Displays the relationship between each advertising channel (TV, radio, and newspaper) and sales.

### 2. Correlation Heatmap

File: `outputs/advertising_corr.png`

Displays the correlation matrix for TV, radio, newspaper, and sales.

## Sample Prediction

The function-based implementation predicts sales using the following sample input:

```python
TV = 150
Radio = 30
Newspaper = 25
```

The predicted sales value is displayed in the terminal when the program runs.

## Repository Structure

```text
04-Advertising-Sales-Prediction/
│
├── README.md
├── Advertisement.csv
│
├── 01-advertising_linear_regression.py
│
├── 02-advertisement_sales_prediction_function_based.py
│
└── outputs/
    ├── advertising_scatter.png
    └── advertising_corr.png
```

## Installation and Setup

### 1. Open the Project Directory

Open the `04-Advertising-Sales-Prediction` folder in your terminal or IDE.

If you have cloned the parent repository, navigate to this case-study folder:

```bash
cd 04-Advertising-Sales-Prediction
```

### 2. Install Dependencies

```bash
pip install numpy pandas matplotlib scikit-learn
```

### 3. Run the Step-by-Step Implementation

```bash
python 01-advertising_linear_regression.py
```

### 4. Run the Function-Based Implementation

```bash
python 02-advertisement_sales_prediction_function_based.py
```

The second program creates the `outputs/` directory if it does not exist and saves both visualization images there.

## Learning Outcomes

- Understanding supervised machine learning for regression problems.
- Understanding the working of Linear Regression.
- Performing exploratory data analysis using Pandas.
- Understanding independent and dependent variables.
- Applying train-test splitting.
- Training and evaluating a regression model using Scikit-learn.
- Interpreting model coefficients and intercept.
- Evaluating regression models using R2, MSE, and RMSE.
- Creating scatter plots and correlation heatmaps using Matplotlib.
- Organizing a machine learning workflow using reusable functions.

## Author

**Ajay Rajendra Bhoge**

GitHub: [AjayBhoge](https://github.com/ajaybhoge)
