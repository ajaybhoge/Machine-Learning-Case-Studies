# Iris Flower Classification - Decision Tree Classifier

## Overview

This case study demonstrates a supervised machine learning classification workflow using the Iris dataset available in Scikit-learn. A Decision Tree Classifier is trained to predict the species of an Iris flower from four measurements: sepal length, sepal width, petal length, and petal width.

The program evaluates the trained model on a held-out test dataset and generates a visual representation of the decision tree.

## Objective

- Understand a supervised multi-class classification problem.
- Load and explore a built-in dataset using Scikit-learn.
- Separate input features and target labels.
- Split the dataset into training and testing subsets.
- Train a Decision Tree Classifier.
- Evaluate predictions using accuracy and a classification report.
- Visualize and save the trained decision tree.

## Dataset

The project uses Scikit-learn's built-in **Iris dataset**; no external dataset download is required.

| Dataset detail | Description |
| --- | --- |
| Samples | 150 flower records |
| Input features | 4 measurements |
| Target classes | 3 Iris species |
| Classes | Setosa, Versicolor, Virginica |

**Input features:**

- Sepal length (cm)
- Sepal width (cm)
- Petal length (cm)
- Petal width (cm)

**Target:** Iris flower species.

## Technologies Used

- Python
- NumPy (used by the Scikit-learn data workflow)
- Matplotlib
- Scikit-learn

## Algorithm Implemented

| No. | Algorithm | Implementation |
| --- | --- | --- |
| 1 | Decision Tree Classifier | `iris_decision_tree.py` |

The model uses the default Gini impurity criterion and is initialized with `random_state=42` for reproducible model training. The dataset is split into 50% training data and 50% testing data using `random_state=42`.

## Implementation Workflow

1. **Load dataset:** Load the Iris dataset using `load_iris()`.
2. **Prepare features and target:** Store the measurements in `X` and species labels in `y`.
3. **Split data:** Use `train_test_split()` to create training and testing subsets.
4. **Create model:** Initialize `DecisionTreeClassifier`.
5. **Train model:** Fit the classifier using the training data.
6. **Predict:** Generate predictions for the test data.
7. **Evaluate:** Calculate accuracy and display the precision, recall, F1-score, and support for each class.
8. **Visualize:** Plot the trained decision tree and save it as a PNG image.

## Repository Structure

```text
Iris-Classification/
│
├── README.md
├── iris_decision_tree.py
│
└── outputs/
    └── iris_decision_tree_classifier.png
```

## Model Evaluation

The model is evaluated using:

- **Accuracy Score:** Overall proportion of correctly classified test samples.
- **Precision:** Proportion of predicted samples for a class that are correct.
- **Recall:** Proportion of actual samples for a class that are correctly identified.
- **F1-Score:** Harmonic mean of precision and recall.

### Sample result from the current implementation

With the configured 50:50 train-test split and `random_state=42`, the revised program produced:

| Metric | Result |
| --- | ---: |
| Accuracy | 90.67% |
| Test samples | 75 |

The exact result depends on the dataset split and model configuration. Re-run the script to reproduce the result with the settings documented above.

## Decision Tree Visualization

The program automatically creates the `outputs` directory (if it does not exist) and saves the trained tree visualization at:

`outputs/iris_decision_tree_classifier.png`

![Iris Decision Tree Classifier](outputs/iris_decision_tree_classifier.png)

## How to Run

### 1. Open the project directory

Open a terminal in the directory containing `iris_decision_tree.py`.

### 2. (Optional) Create and activate a virtual environment

**Windows:**

```bash
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux:**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install matplotlib scikit-learn
```

### 4. Run the program

```bash
python iris_decision_tree.py
```

The terminal displays the model accuracy and classification report. The decision tree image is saved in the `outputs` directory and displayed when a graphical Matplotlib environment is available.

## Learning Outcomes

- Understanding supervised machine learning and multi-class classification.
- Working with Scikit-learn's built-in datasets.
- Preparing training and testing datasets.
- Training and evaluating a Decision Tree Classifier.
- Interpreting Gini impurity, tree splits, and predicted classes in a decision tree visualization.
- Saving model evaluation output and visualizations.

## Author

**Ajay Rajendra Bhoge**

GitHub: [AjayBhoge](https://github.com/ajaybhoge)
