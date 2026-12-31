# California Housing Prediction

## Overview

This case study demonstrates the implementation and evaluation of Machine Learning regression algorithms for predicting California housing values using Python and Scikit-learn.

Three regression approaches are implemented: an individual Decision Tree model, Gradient Boosting, and Bagging. The programs use the same dataset split so their evaluation metrics can be compared.

## Objective

- Understand the California Housing regression problem.
- Load and inspect the supplied housing dataset.
- Separate input features and the target variable.
- Split the dataset into training and testing sets.
- Implement individual and ensemble regression algorithms.
- Evaluate and compare model performance using regression metrics.

## Technologies Used

- Python
- Pandas
- Scikit-learn

## Dataset Information

**Dataset file:** `california_housing.csv`

The supplied CSV contains **20,640 records** and **9 columns**: eight input features and one target column.

### Input Features

| No. | Feature | Description |
| --- | --- | --- |
| 1 | `MedInc` | Median income |
| 2 | `HouseAge` | Median house age |
| 3 | `AveRooms` | Average number of rooms |
| 4 | `AveBedrms` | Average number of bedrooms |
| 5 | `Population` | Population |
| 6 | `AveOccup` | Average household occupancy |
| 7 | `Latitude` | Geographic latitude |
| 8 | `Longitude` | Geographic longitude |

**Target:** `target` — the housing value to be predicted.

The programs read the CSV directly. Keep the dataset in the project root directory, alongside this README.

## Algorithms Implemented

| No. | Algorithm | Implementation |
| --- | --- | --- |
| 1 | Decision Tree Regressor | `decision_tree_regressor.py` |
| 2 | Gradient Boosting Regressor | `gradient_boosting_regressor.py` |
| 3 | Bagging Regressor | `bagging_regressor.py` |

## Repository Structure

```text
08-California-Housing-Prediction/
│
├── README.md
├── california_housing.csv
│
├── models/
│   ├── decision_tree_regressor.py
│   ├── gradient_boosting_regressor.py
│   └── bagging_regressor.py
│
└── outputs/
```

## Implementation Workflow

Each program follows the same general workflow:

1. **Load the data:** Read `california_housing.csv` using Pandas and inspect its shape and first records.
2. **Separate features and labels:** Store the input columns in `X` and the `target` column in `Y`.
3. **Train-test split:** Use `train_test_split()` with 80% training data, 20% testing data, and `random_state=42`.
4. **Create the model:** Initialize the selected regression algorithm.
5. **Train the model:** Fit the model using `X_train` and `Y_train`.
6. **Test the model:** Predict target values for `X_test`.
7. **Evaluate the model:** Calculate Mean Squared Error and R-squared score.

### Model Configuration

**Decision Tree Regressor**
- Uses `DecisionTreeRegressor`.
- Uses `random_state=42` for reproducibility.

**Gradient Boosting Regressor**
- Estimators: `100`
- Learning rate: `0.1`
- Maximum tree depth: `3`
- Random state: `42`

**Bagging Regressor**
- Base estimator: `DecisionTreeRegressor`
- Number of estimators: `10`
- Random state: `42`

## Installation

Install Python, then install the required packages:

```bash
pip install pandas scikit-learn
```

## Running the Project

Run the programs from the project root directory:

```bash
python models/decision_tree_regressor.py
```

```bash
python models/gradient_boosting_regressor.py
```

```bash
python models/bagging_regressor.py
```

Each program prints:
- Dataset shape and first few records
- Feature and target shapes
- Mean Squared Error (MSE)
- R-squared (R2) score

The dataset path is resolved relative to each Python file, so the programs can also be launched from another working directory.

## Model Evaluation

The models are evaluated using the following regression metrics:

- **Mean Squared Error (MSE):** Measures the average squared difference between actual and predicted values. Lower values indicate smaller squared prediction errors.
- **R-squared (R2) Score:** Measures the proportion of target variance explained by the model. A higher value generally indicates a better fit.

### Reference Results

The following results were obtained by running the supplied dataset with the model configurations documented above and an 80:20 split using `random_state=42`.

| Algorithm | Mean Squared Error (MSE) | R2 Score |
| --- | ---: | ---: |
| Decision Tree Regressor | 0.4952 | 0.6221 |
| Gradient Boosting Regressor | 0.2940 | 0.7756 |
| Bagging Regressor | 0.2824 | 0.7845 |

*Note: Small differences may occur with different library versions or execution environments.*

## Learning Outcomes

- Understanding regression problems and continuous-value prediction.
- Working with a structured housing dataset using Pandas.
- Applying training and testing data splits.
- Understanding Decision Tree regression.
- Understanding ensemble learning through Bagging and Boosting.
- Evaluating regression models using MSE and R-squared.
- Comparing individual estimators with ensemble methods.

## Author

**Ajay Rajendra Bhoge**

GitHub: [AjayBhoge](https://github.com/ajaybhoge)
