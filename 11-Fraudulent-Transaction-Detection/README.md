# Fraudulent Transaction Detection

## Overview

This case study focuses on identifying potentially fraudulent financial transactions using Machine Learning classification algorithms and ensemble learning techniques.

A financial institution wants to distinguish normal transactions from potentially fraudulent transactions. The dataset contains transaction-related attributes, and the `Fraud` column is used as the target variable.

The project implements five classification models and evaluates their performance using standard classification metrics.

## Objective

- Understand the fraudulent transaction detection problem.
- Load and prepare transaction data for classification.
- Split the dataset into training and testing sets.
- Implement individual classification algorithms.
- Explore ensemble learning techniques such as Bagging, Boosting, and Voting.
- Evaluate model predictions using Accuracy, Precision, Recall, F1 Score, and Confusion Matrix.
- Compare model performance using a consistent data split and evaluation approach.

## Technologies Used

- Python
- Pandas
- Scikit-learn

## Dataset Information

**Dataset file:** `Fraudulent_Transaction_Detection.csv`

**Total records:** 130  
**Total columns:** 8  
**Input features:** 7  
**Target column:** `Fraud`

### Target Classes

| Target Value | Transaction Type |
| --- | --- |
| 0 | Normal Transaction |
| 1 | Fraudulent Transaction |

### Dataset Features

| No. | Feature | Description |
| --- | --- | --- |
| 1 | `TransactionAmount` | Amount involved in the transaction |
| 2 | `TransactionHour` | Hour at which the transaction occurred |
| 3 | `AccountAgeMonths` | Age of the account in months |
| 4 | `PreviousTransactions` | Number of previous transactions |
| 5 | `LocationDifferenceKm` | Difference in location measured in kilometres |
| 6 | `DeviceType` | Encoded device type |
| 7 | `FailedLoginAttempts` | Number of failed login attempts |

### Target Distribution

| Class | Count |
| --- | ---: |
| Normal transactions (0) | 100 |
| Fraudulent transactions (1) | 30 |

The supplied dataset contains 130 records, with fewer fraudulent transactions than normal transactions. This class imbalance makes it important to examine Recall, Precision, and F1 Score in addition to Accuracy.

**Dataset note:** The uploaded CSV is used directly by the programs. An external dataset source is not specified in the supplied project files.

## Algorithms Implemented

| No. | Algorithm | Implementation |
| --- | --- | --- |
| 1 | Decision Tree Classifier | `decision_tree_classifier.py` |
| 2 | Bagging Classifier | `bagging_classifier.py` |
| 3 | Random Forest Classifier | `random_forest_classifier.py` |
| 4 | AdaBoost Classifier | `adaboost_classifier.py` |
| 5 | Voting Classifier – Hard | `voting_classifier_hard.py` |

### Model Details

**1. Decision Tree Classifier**

Uses a tree-based classification approach to learn decision rules from transaction features and predict the target class.

**2. Bagging Classifier**

Uses a collection of Decision Tree estimators trained on different sampled subsets of the training data. The predictions are combined to produce the final classification.

**3. Random Forest Classifier**

Uses an ensemble of decision trees. The implementation uses 100 estimators to generate the classification result.

**4. AdaBoost Classifier**

Uses boosting to combine a sequence of weak learners, giving greater attention to observations that were incorrectly classified by earlier learners.

**5. Voting Classifier – Hard**

Combines three different classifiers:
- Logistic Regression
- Decision Tree Classifier
- K-Nearest Neighbors (KNN)

The final prediction is determined by majority voting. StandardScaler is included in pipelines for Logistic Regression and KNN.

## Repository Structure

```text
12-Fraudulent-Transaction-Detection/
│
├── README.md
├── Fraudulent_Transaction_Detection.csv
│
├── models/
│   ├── decision_tree_classifier.py
│   ├── bagging_classifier.py
│   ├── random_forest_classifier.py
│   ├── adaboost_classifier.py
│   └── voting_classifier_hard.py
│
└── outputs/
    └── .gitkeep
```

## Workflow

### 1. Dataset Loading

- Read the CSV dataset using Pandas.
- Separate the input features (`X`) and target (`y`).
- Use `Fraud` as the target column.
- Validate the target column and input data before training.

### 2. Train-Test Split

- Split the dataset into 70% training data and 30% testing data.
- Use `random_state=42` to make the split reproducible.
- Use stratified sampling to preserve the target-class proportions in both sets.

### 3. Model Training

- Train each of the five classification models independently.
- Use the same training and testing split for a consistent comparison.

### 4. Model Evaluation

Each implementation evaluates its predictions using:

- **Accuracy:** Overall proportion of correctly classified transactions.
- **Precision:** Proportion of predicted fraudulent transactions that are actually fraudulent.
- **Recall:** Proportion of actual fraudulent transactions correctly identified.
- **F1 Score:** Harmonic mean of Precision and Recall.
- **Confusion Matrix:** Displays actual and predicted class counts.

The confusion matrix uses the class order `[0, 1]`, so its rows represent actual classes and its columns represent predicted classes.

## Installation

Make sure Python is installed. Install the required libraries using:

```bash
pip install pandas scikit-learn
```

## Running the Project

Open a terminal in the project root directory.

Run each model separately:

```bash
python models/decision_tree_classifier.py
```

```bash
python models/bagging_classifier.py
```

```bash
python models/random_forest_classifier.py
```

```bash
python models/adaboost_classifier.py
```

```bash
python models/voting_classifier_hard.py
```

Each program loads the CSV file from the project root, trains its respective model, and prints the evaluation metrics in the terminal.

## Model Evaluation

The programs display the following results for each model:

```text
Accuracy :
Precision:
Recall   :
F1 Score :
Confusion Matrix:
```

Actual metric values should be recorded after running the programs in the target environment. No performance values are assumed or hardcoded in this README.

For fraud detection, Recall is especially important because it indicates how many actual fraudulent transactions the model successfully identifies. Precision should also be considered to understand how many flagged transactions are genuinely fraudulent.

## Outputs

The `outputs/` directory is reserved for future generated reports, model files, or visualizations.

The current implementations print evaluation results directly to the terminal and do not save trained models or output reports.

## Learning Outcomes

- Understanding binary classification for fraud detection.
- Working with transaction-related tabular data.
- Applying train-test splitting and stratified sampling.
- Understanding Decision Tree classification.
- Exploring ensemble methods: Bagging, Random Forest, and AdaBoost.
- Understanding hard voting with heterogeneous classifiers.
- Applying feature scaling through Scikit-learn pipelines.
- Evaluating imbalanced classification problems using Precision, Recall, F1 Score, and Confusion Matrix.

## Author

**Ajay Rajendra Bhoge**

GitHub: [AjayBhoge](https://github.com/ajaybhoge)
