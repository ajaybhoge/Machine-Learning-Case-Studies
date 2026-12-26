# Ball Classification using Decision Tree Classifier

## Overview

This case study demonstrates the fundamentals of Machine Learning classification using Python and Scikit-learn.

The objective is to classify balls into two categories: **Tennis Ball** and **Cricket Ball**, based on their numerical feature and surface texture (Rough or Smooth).

The implementation follows a step-by-step approach, starting with raw dataset creation and categorical feature encoding, followed by independent and dependent variable preparation, training data selection, Decision Tree model construction, and prediction.

It provides a practical understanding of supervised learning and how a classification model learns patterns from labelled training data to predict categories for unseen inputs.

## Objective

- Understand the fundamentals of supervised machine learning.
- Understand classification problems and labelled datasets.
- Represent input features and target labels.
- Perform numerical encoding of categorical features.
- Understand independent and dependent variables.
- Prepare training and testing datasets.
- Implement a Decision Tree Classifier using Scikit-learn.
- Train the classification model using `fit()`.
- Generate predictions using `predict()`.

## Technologies Used

- Python
- Scikit-learn (Machine Learning)

## Dataset Information

The case study uses a small, manually defined dataset containing ball characteristics and their corresponding categories.

**Input Features:**

1. Numerical Feature – Represents the numerical measurement associated with each ball.
2. Texture – Represents the surface texture of the ball.

**Target Variable:**

- Ball Type – Identifies whether the ball belongs to the Tennis or Cricket category.

### Feature Encoding

Categorical values are converted into numerical representations to make them suitable for machine learning algorithms.

| Attribute | Original Value | Encoded Value |
|---|---|---|
| Texture | Rough | 1 |
| Texture | Smooth | 0 |
| Ball Type | Tennis | 1 |
| Ball Type | Cricket | 2 |

### Dataset Representation

Each input record consists of two features:

```python
[ Numerical_Feature, Texture ]
```

Example:

```python
[35, 1]   # Rough surface
[95, 0]   # Smooth surface
```

The corresponding target labels are represented as:

```python
1  # Tennis
2  # Cricket
```

## Algorithms Implemented

| No. | Algorithm | Implementation |
|---|---|---|
| 1 | Decision Tree Classifier | `sklearn.tree.DecisionTreeClassifier` |

### Decision Tree Classifier

A Decision Tree is a supervised machine learning algorithm used for classification and regression tasks.

It learns decision rules from training data by splitting the dataset based on feature values and uses the resulting decision structure to predict the target category.

In this case study, the Decision Tree Classifier learns from the numerical features and their corresponding ball categories to classify new ball observations.

**Scikit-learn implementation:**

```python
from sklearn import tree

model = tree.DecisionTreeClassifier()

model = model.fit(Independant, Dependant)

Result = model.predict([[35, 1], [95, 0]])
```

## Implementation Workflow

The case study is divided into six Python programs, demonstrating the progression from raw data to machine learning predictions.

### 1. Raw Dataset Creation

**File:** `Ball_Classification1.py`

- Creates the initial dataset using numerical and categorical features.
- Defines the corresponding target labels.
- Represents ball characteristics using original values.

### 2. Feature Encoding

**File:** `Ball_Classification2.py`

- Converts categorical texture values into numerical representations.
- Encodes target labels into numerical categories.
- Prepares the dataset for machine learning implementation.

### 3. Independent and Dependent Variables

**File:** `Ball_Classification3.py`

- Separates the input features into independent variables.
- Defines the target labels as dependent variables.
- Establishes the relationship between input data and output categories.

### 4. Scikit-learn Integration

**File:** `Ball_Classification4.py`

- Introduces the Scikit-learn Decision Tree module.
- Prepares the independent and dependent variables for classification.
- Demonstrates the initial integration of the machine learning library.

### 5. Training and Testing Data Preparation

**File:** `Ball_Classification5.py`

- Separates the dataset into training and testing records.
- Uses 13 records for model training.
- Keeps 2 records for testing and prediction.

### 6. Model Training and Prediction

**File:** `Ball_Classification6.py`

- Creates a Decision Tree Classifier using `DecisionTreeClassifier()`.
- Trains the model using the `fit()` method.
- Provides unseen input records to the trained model.
- Generates predictions using the `predict()` method.

## Model Training and Prediction

The final implementation uses the following training dataset:

- Training samples: 13
- Testing samples: 2
- Classification algorithm: Decision Tree Classifier

**Sample testing features:**

```python
[[35, 1], [95, 0]]
```

**Model prediction:**

```python
Result = model.predict([[35, 1], [95, 0]])
```

**Output:**

```text
Ball Classification Case Study
Predicted result of model is : [1 2]
```

### Prediction Interpretation

| Input Features | Predicted Label | Classification |
|---|---:|---|
| `[35, 1]` | 1 | Tennis Ball |
| `[95, 0]` | 2 | Cricket Ball |

The trained model successfully predicts the two ball categories for the supplied testing records.

## Repository Structure

```text
01-Ball-Classification/
│
├── Ball_Classification1.py
├── Ball_Classification2.py
├── Ball_Classification3.py
├── Ball_Classification4.py
├── Ball_Classification5.py
├── Ball_Classification6.py
│
└── README.md
```

## Dependencies

Install Python and Scikit-learn before executing the final implementation.

**Install Scikit-learn:**

```bash
pip install scikit-learn
```

No external dataset is required because the training and testing data are defined directly inside the Python programs.

## Running the Project

**Step 1: Clone the Repository**

```bash
git clone https://github.com/SurajGardi/Machine-Learning-Case-Studies.git
```

**Step 2: Navigate to the Case Study Directory**

```bash
cd Machine-Learning-Case-Studies/01-Ball-Classification
```

**Step 3: Install Dependencies**

```bash
pip install scikit-learn
```

**Step 4: Execute the Programs**

Run the Python files individually to understand each implementation stage.

```bash
python Ball_Classification1.py
python Ball_Classification2.py
python Ball_Classification3.py
python Ball_Classification4.py
python Ball_Classification5.py
python Ball_Classification6.py
```

The final program trains the Decision Tree model and displays the predicted ball categories.

## Learning Outcomes

- Understanding supervised machine learning and classification.
- Understanding categorical feature encoding.
- Differentiating independent and dependent variables.
- Understanding training and testing data.
- Learning the fundamentals of Decision Tree classification.
- Implementing machine learning models using Scikit-learn.
- Understanding model training through `fit()`.
- Generating predictions using `predict()`.
- Understanding the practical workflow of a basic classification problem.

## Author

**Ajay Rajendra Bhoge**

GitHub: [AjayBhoge](https://github.com/ajaybhoge)

Project Repository: [Machine Learning Case Studies](https://github.com/ajaybhoge/Machine-Learning-Case-Studies)