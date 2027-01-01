# Customer Loan Approval Using Voting Classification

## Overview

This case study demonstrates a Machine Learning classification approach for predicting whether a customer's loan application will be approved or rejected.

The project uses customer information such as age, income, credit score, existing loan status, employment experience and requested loan amount. Three individual classification algorithms are trained and evaluated, followed by Hard Voting and Soft Voting ensemble classifiers.

The implementation uses Python and Scikit-learn and compares the predictive accuracy of all five models on the same test dataset.

## Objective

- Understand the customer loan approval classification problem.
- Load and inspect the loan approval dataset.
- Check the dataset for missing values.
- Separate input features and the target variable.
- Split the dataset into training and testing subsets.
- Implement Logistic Regression, Decision Tree and K-Nearest Neighbors.
- Apply Hard Voting and Soft Voting classification.
- Evaluate and compare the accuracy of all implemented models.

## Technologies Used

- Python
- Pandas
- Scikit-learn

## Dataset Information

**Dataset file:** `Customer_Loan_Approval.csv`

The supplied dataset contains 50 records and 7 columns: 6 input features and 1 target column.

### Input Features

| No. | Feature | Description |
| --- | --- | --- |
| 1 | `Age` | Age of the customer |
| 2 | `Income` | Customer's income |
| 3 | `CreditScore` | Customer's credit score |
| 4 | `ExistingLoan` | Indicates whether the customer has an existing loan |
| 5 | `EmploymentExperience` | Customer's employment experience |
| 6 | `LoanAmount` | Loan amount requested by the customer |

### Target Variable

`LoanApproved`

- `0` – Loan Rejected
- `1` – Loan Approved

### Dataset Summary

| Property | Value |
| --- | --- |
| Total Records | 50 |
| Total Columns | 7 |
| Input Features | 6 |
| Target Column | `LoanApproved` |
| Missing Values | 0 |
| Training Data | 70% (35 records) |
| Testing Data | 30% (15 records) |
| Random State | 42 |

The dataset contains 32 approved-loan records and 18 rejected-loan records.

## Algorithms Implemented

| No. | Algorithm | Implementation |
| --- | --- | --- |
| 1 | Logistic Regression | `LogisticRegression` |
| 2 | Decision Tree Classifier | `DecisionTreeClassifier` |
| 3 | K-Nearest Neighbors | `KNeighborsClassifier` |
| 4 | Hard Voting Classifier | `VotingClassifier(voting="hard")` |
| 5 | Soft Voting Classifier | `VotingClassifier(voting="soft")` |

### Individual Classification Models

**Logistic Regression**

A classification algorithm used to predict the loan approval class based on the input features. The implementation uses `max_iter=1000`.

**Decision Tree Classifier**

A tree-based classification algorithm that learns decision rules from the training dataset. The implementation uses `random_state=42`.

**K-Nearest Neighbors (KNN)**

A distance-based classification algorithm that predicts the class using the five nearest training samples (`n_neighbors=5`).

### Ensemble Classification Models

**Hard Voting Classifier**

Combines the predictions of Logistic Regression, Decision Tree and KNN. The final prediction is based on the majority class vote.

**Soft Voting Classifier**

Combines the predicted class probabilities from the three base classifiers. The class with the highest average probability is selected.

## Workflow

### 1. Dataset Loading

- Load `Customer_Loan_Approval.csv` using Pandas.
- Display the dataset shape.
- Display the first five records.

### 2. Missing Value Checking

- Check each dataset column for missing values.
- The supplied dataset contains no missing values.

### 3. Feature and Target Separation

- Separate the six input features from `LoanApproved`.
- Use the remaining columns as model input variables.

### 4. Train-Test Split

- Split the dataset into 70% training data and 30% testing data.
- Use `random_state=42` for reproducibility.
- Apply stratified sampling to preserve class proportions.

### 5. Model Training

- Train Logistic Regression.
- Train Decision Tree Classifier.
- Train K-Nearest Neighbors.

### 6. Voting Classifier Construction

- Combine the three classifiers using Hard Voting.
- Combine the three classifiers using Soft Voting.
- Fit and evaluate both voting classifiers.

### 7. Model Evaluation and Comparison

- Calculate the accuracy of each individual classifier.
- Calculate the accuracy of both voting classifiers.
- Display all accuracy values in a comparison table.
- Identify the model with the highest test accuracy.

## Repository Structure

```text
11-Customer-Loan-Approval/
│
├── README.md
├── Customer_Loan_Approval.csv
│
├── models/
│   └── Customer_Loan_Approval_Using_Voting_Classification.py
│
└── outputs/
    └── .gitkeep
```

## Dependencies

Install the required Python packages before running the project:

```bash
pip install pandas scikit-learn
```

## Running the Project

Run the following command from the `11-Customer-Loan-Approval` project directory:

```bash
python models/Customer_Loan_Approval_Using_Voting_Classification.py
```

The program loads the CSV dataset, checks missing values, trains all five model configurations, evaluates their accuracy and displays a comparison.

## Model Evaluation

The models are evaluated using **Accuracy Score** on the test dataset.

Accuracy is calculated as:

```text
Accuracy = Correct Predictions / Total Predictions
```

### Observed Results

Using the supplied dataset and the implementation's 70:30 stratified split with `random_state=42`, the program produced the following results:

| No. | Model | Test Accuracy |
| --- | --- | ---: |
| 1 | Logistic Regression | 93.33% |
| 2 | Decision Tree | 93.33% |
| 3 | KNN | 93.33% |
| 4 | Hard Voting | 93.33% |
| 5 | Soft Voting | 93.33% |

**Observation:** All five models achieved the same accuracy on this particular test split. The result is specific to the supplied dataset and split; it does not establish that the models will have identical performance on other data.

## Learning Outcomes

- Understanding a binary classification problem.
- Working with a structured customer loan dataset using Pandas.
- Separating input features and target variables.
- Applying stratified train-test splitting.
- Implementing Logistic Regression, Decision Tree and KNN.
- Understanding the difference between Hard Voting and Soft Voting.
- Comparing individual classifiers with ensemble classification.
- Evaluating classification models using accuracy.

## Author

**Ajay Rajendra Bhoge**

GitHub: [AjayBhoge](https://github.com/ajaybhoge)