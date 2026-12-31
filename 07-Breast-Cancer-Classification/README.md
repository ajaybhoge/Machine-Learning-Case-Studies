# Breast Cancer Classification

## Overview

This case study explores breast cancer classification using Python and Scikit-learn. It implements individual classification algorithms and ensemble learning techniques to classify observations into the two target categories available in the supplied Breast Cancer Wisconsin Diagnostic dataset.

The project contains seven model implementations, each using the same dataset and train-test split settings so their results can be compared consistently. It also includes a separate industrial-style Random Forest pipeline based on the workflow provided in the reference PDF.

> **Important:** This is an educational machine learning project. It is not intended for clinical use or as a substitute for professional medical diagnosis.

## Objective

- Understand the breast cancer classification problem.
- Load and prepare a labelled dataset.
- Separate input features and target labels.
- Split data into training and testing sets.
- Implement individual classification algorithms.
- Explore ensemble learning techniques.
- Evaluate model predictions using classification metrics.
- Understand preprocessing pipelines, missing-value imputation and model persistence.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Joblib (industrial pipeline only)

## Dataset Information

### Main dataset: `breast_cancer.csv`

The seven model programs use the supplied `breast_cancer.csv` file.

- Dataset: Breast Cancer Wisconsin Diagnostic dataset
- Number of records: 569
- Number of input features: 30
- Target column: `target`
- Target values in this CSV:
  - `0` – Malignant
  - `1` – Benign

The 30 input columns describe characteristics computed from digitized images of breast mass cell nuclei. The target column contains the class label.

The dataset contains 357 records with target `1` and 212 records with target `0`.

### Separate industrial pipeline dataset

`industrial_random_forest_pipeline.py` follows the industrial workflow in the supplied reference PDF. It expects the original UCI Breast Cancer Wisconsin (Original) raw file named `breast-cancer-wisconsin.data`.

This is a **different dataset format** from the supplied `breast_cancer.csv`:

- Original dataset features: 9
- Identifier column: `CodeNumber`
- Target column: `CancerType`
- Target values: `2` – Benign, `4` – Malignant
- Missing values are represented by `?`

The raw `.data` file is not included in this repository. Add that file beside the generated CSV in the project root before running the industrial pipeline.

## Algorithms Implemented

| No. | Algorithm | Python File |
| --- | --- | --- |
| 1 | Logistic Regression | `logistic_regression.py` |
| 2 | Decision Tree Classifier | `decision_tree_classifier.py` |
| 3 | Random Forest Classifier | `random_forest_classifier.py` |
| 4 | Bagging Classifier (Decision Tree base estimator) | `bagging_classifier.py` |
| 5 | AdaBoost Classifier | `adaboost_classifier.py` |
| 6 | Voting Classifier – Hard Voting | `voting_classifier_hard.py` |
| 7 | Voting Classifier – Soft Voting | `voting_classifier_soft.py` |

### Additional industrial implementation

| Implementation | Python File |
| --- | --- |
| Random Forest with preprocessing Pipeline, SimpleImputer and Joblib | `industrial_random_forest_pipeline.py` |

## Implementation Details

The seven model programs follow this workflow:

1. **Load dataset:** Read `breast_cancer.csv` using Pandas.
2. **Separate features and labels:** Use all columns except `target` as input features.
3. **Train-test split:** Use an 80:20 split with `random_state=42` and stratification on the target.
4. **Feature scaling:** Apply `StandardScaler`. The scaler is fitted on the training data and then applied to the test data using `transform`.
5. **Model creation:** Create the selected Scikit-learn classifier.
6. **Model training:** Fit the model using the training data.
7. **Prediction:** Generate predictions for the test data.
8. **Evaluation:** Display accuracy, classification report and confusion matrix.

The industrial pipeline is separate. It converts the original `.data` file into a CSV, replaces `?` with missing values, imputes missing feature values using `SimpleImputer(strategy="median")`, and trains a `RandomForestClassifier` with 300 estimators inside a Scikit-learn `Pipeline`. It uses a 70:30 stratified split and saves/loads the fitted pipeline using Joblib.

## Repository Structure

```text
07-Breast-Cancer-Classification/
│
├── README.md
├── breast_cancer.csv
│
├── models/
│   ├── logistic_regression.py
│   ├── decision_tree_classifier.py
│   ├── random_forest_classifier.py
│   ├── bagging_classifier.py
│   ├── adaboost_classifier.py
│   ├── voting_classifier_hard.py
│   ├── voting_classifier_soft.py
│   └── industrial_random_forest_pipeline.py
│
└── outputs/
    └── .gitkeep
```

## Installation

Install Python, then install the required packages:

```bash
pip install pandas numpy matplotlib scikit-learn joblib
```

`joblib` and `matplotlib` are required by the additional industrial pipeline. The seven standard model programs use Pandas and Scikit-learn.

## Running the Project

Open a terminal in the project root directory.

Run any one of the seven model implementations from the `models` directory:

```bash
cd models
python logistic_regression.py
```

Other program commands:

```bash
python decision_tree_classifier.py
python random_forest_classifier.py
python bagging_classifier.py
python adaboost_classifier.py
python voting_classifier_hard.py
python voting_classifier_soft.py
```

Each program reads `../breast_cancer.csv`, so run it with the current working directory set to the `models` folder.

### Running the industrial pipeline

Place `breast-cancer-wisconsin.data` in the project root directory. Then run:

```bash
cd models
python industrial_random_forest_pipeline.py
```

The script creates `breast-cancer-wisconsin.csv` in the project root if it does not already exist. The trained pipeline is saved as `outputs/bc_rf_pipeline.joblib`.

## Model Evaluation

The seven model implementations display:

- **Accuracy Score:** Overall proportion of correct predictions.
- **Classification Report:** Precision, recall, F1-score and support for each class.
- **Confusion Matrix:** Counts of correct and incorrect predictions for each class.

The industrial pipeline additionally displays feature importance and a plotted confusion matrix.

Actual model scores should be recorded only after running the programs in the target environment. Results can vary with library versions and implementation settings; no unverified accuracy values are claimed here.

## Understanding the Ensemble Techniques

- **Random Forest:** Combines predictions from multiple decision trees.
- **Bagging:** Trains multiple base estimators on bootstrap samples and combines their predictions. This implementation uses Decision Trees as base estimators.
- **AdaBoost:** Builds a sequence of weak learners, giving more attention to observations misclassified by earlier learners.
- **Hard Voting:** Uses the class predicted by the majority of the individual classifiers.
- **Soft Voting:** Combines predicted class probabilities and selects the class with the highest average probability.

## Learning Outcomes

- Understanding supervised classification.
- Working with a real-world-style labelled dataset.
- Applying feature scaling without fitting on test data.
- Implementing Logistic Regression and Decision Tree classifiers.
- Understanding Random Forest, Bagging and Boosting.
- Comparing hard voting and soft voting.
- Evaluating classification models using standard metrics.
- Understanding preprocessing pipelines and median imputation.
- Saving and loading a trained Scikit-learn pipeline using Joblib.

## Notes

- The seven model scripts use `breast_cancer.csv` and the `target` values `0` and `1`.
- The industrial pipeline uses the separate original Wisconsin `.data` format and target values `2` and `4`.
- The industrial `.data` source file must be supplied separately; it is not included in this project package.
- Model performance should not be interpreted as medical evidence or used to make healthcare decisions.

## Author

**Ajay Rajendra Bhoge**

GitHub: [AjayBhoge](https://github.com/ajaybhoge)
