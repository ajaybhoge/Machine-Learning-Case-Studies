# Titanic Survival Prediction

## Overview

This case study demonstrates a Machine Learning classification model that predicts whether a passenger survived the Titanic disaster using passenger-related information.

The project uses **Logistic Regression**, implemented with Python and Scikit-learn. It also demonstrates model persistence by saving the trained model to a `.pkl` file using Joblib and loading it later to make predictions without retraining.

## Objective

- Understand the Titanic passenger survival prediction problem.
- Load and explore the dataset using Pandas.
- Clean and preprocess passenger information.
- Handle missing values in the dataset.
- Convert categorical data into numerical features.
- Split the dataset into training and testing sets.
- Train a Logistic Regression classification model.
- Evaluate model performance.
- Save and load a trained model for future predictions.

## Technologies Used

- Python
- Pandas
- Joblib
- Scikit-learn

## Algorithm Implemented

| No. | Algorithm | Implementation |
| --- | --- | --- |
| 1 | Logistic Regression | `logistic_regression.py` |

## Dataset Information

**Dataset file:** `titanic_dataset.csv`

The supplied Titanic dataset contains **1,309 records and 10 columns**.

| Column | Description |
| --- | --- |
| `Passengerid` | Passenger identifier; excluded from model training |
| `Age` | Passenger age |
| `Fare` | Passenger ticket fare |
| `Sex` | Sex value encoded numerically in the supplied dataset |
| `sibsp` | Number of siblings/spouses aboard |
| `Parch` | Number of parents/children aboard |
| `zero` | Unused column; excluded from model training |
| `Pclass` | Passenger ticket class |
| `Embarked` | Embarkation category encoded numerically |
| `Survived` | Target variable |

**Target variable: `Survived`**

- `0` – Did not survive
- `1` – Survived

The supplied CSV contains two missing values in the `Embarked` column. The preprocessing function fills missing `Age` and `Fare` values with their medians and missing `Embarked` values with its mode. The current supplied CSV has no missing `Age` or `Fare` values.

> The `Sex` and `Embarked` values are used according to the numerical encoding present in the supplied CSV. The prediction program asks for those encoded values; it does not assume a different encoding.

## Workflow

### 1. Data Loading

- Read the Titanic dataset using Pandas.
- Display the first five records.
- Check that the dataset file is available.

### 2. Data Preprocessing

- Remove unused columns: `Passengerid`, `zero`, and `name` (if present).
- Fill missing `Age` and `Fare` values using their median.
- Fill missing `Embarked` values using its mode.
- Apply One-Hot Encoding to `Embarked` using `pd.get_dummies()`.
- Use `drop_first=True` to avoid a redundant dummy feature.

### 3. Train-Test Split

- Separate the input features (`X`) and target (`y`).
- Split the dataset into 80% training data and 20% testing data.
- Use `random_state=42` for reproducibility.
- Use stratified sampling to preserve the target class distribution.

### 4. Model Training

- Create a `LogisticRegression` classifier.
- Set `max_iter=1000`.
- Train the model using the training dataset.

### 5. Model Evaluation

The model is evaluated using:

- Accuracy Score
- Confusion Matrix
- Classification Report (Precision, Recall and F1-Score)

The actual evaluation values are displayed when the training program is executed. They are intentionally not hard-coded in this README.

### 6. Model Persistence

The trained model is saved using Joblib:

```python
joblib.dump(model, MODEL_PATH)
```

The saved model is stored at:

```text
artifacts/titanic_logistic_regression.pkl
```

This allows the trained model to be reused without repeating the training process.

## Model Loading and Prediction

The second program, `load_titanic_model.py`, demonstrates how to:

1. Load the saved `.pkl` model using `joblib.load()`.
2. Read the model's expected feature names through `feature_names_in_`.
3. Accept passenger information from the user.
4. Apply the same `Embarked` dummy-column encoding used during training.
5. Arrange input columns in the exact order expected by the model.
6. Predict the passenger's survival class.

**Prediction output:**

- `0` – Predicted not to have survived.
- `1` – Predicted to have survived.

## Repository Structure

```text
05-Titanic-Survival-Prediction/
│
├── README.md
├── titanic_dataset.csv
│
├── logistic_regression.py
├── load_titanic_model.py
│
├── artifacts/
│   └── titanic_logistic_regression.pkl
│
└── outputs/
```

## Dependencies

Install the required Python packages:

```bash
pip install pandas joblib scikit-learn
```

## Running the Project

### Step 1: Train and Evaluate the Model

Run the following command from the project directory:

```bash
python logistic_regression.py
```

This program loads the dataset, preprocesses the data, trains and evaluates the Logistic Regression model, and saves the trained model inside the `artifacts` directory.

### Step 2: Load the Model and Make Predictions

After the model has been generated, run:

```bash
python load_titanic_model.py
```

Enter the requested passenger details when prompted.

**Note:** Run the training program before running the prediction program if the saved model does not exist.

## Model Storage

| Item | Details |
| --- | --- |
| Serialization library | Joblib |
| Model file | `titanic_logistic_regression.pkl` |
| Storage directory | `artifacts/` |
| Loading method | `joblib.load()` |
| Purpose | Reuse the trained model without retraining |

**Security note:** Pickle-based model files can execute code when loaded. Only load model artifacts generated by your own trusted training code or obtained from a trusted source. Do not load arbitrary `.pkl` files.

## Learning Outcomes

- Understanding binary classification using Logistic Regression.
- Performing data cleaning and preprocessing.
- Handling missing numerical and categorical values.
- Applying One-Hot Encoding to categorical features.
- Splitting data into training and testing subsets.
- Evaluating classification models using standard metrics.
- Saving and loading trained models using Joblib.
- Making predictions using a previously saved model.

## Author

**Ajay Rajendra Bhoge**

GitHub: [AjayBhoge](https://github.com/ajaybhoge)
