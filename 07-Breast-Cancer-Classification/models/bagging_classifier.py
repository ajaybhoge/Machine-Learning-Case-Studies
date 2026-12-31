"""
Breast Cancer Classification
----------------------------
This program trains and evaluates a machine learning classifier using the
Breast Cancer Wisconsin Diagnostic dataset stored in breast_cancer.csv.

Target values in this dataset:
    0 = Malignant
    1 = Benign

Note: This is an educational machine learning exercise, not a medical
diagnostic tool.
"""

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier

#---------------------------------------------------
# Step 1 : Load the Dataset
#---------------------------------------------------

df = pd.read_csv("../breast_cancer.csv")

print("Shape of Dataset : ", df.shape)
print(df.head())

#---------------------------------------------------
# Step 2 : Separate features and labels
#---------------------------------------------------

X = df.drop("target", axis=1)
Y = df["target"]

print("X Shape : ", X.shape)
print("Y Shape : ", Y.shape)

#---------------------------------------------------
# Step 3 : Split Dataset for Training and Testing
#---------------------------------------------------

X_train, X_test, Y_train, Y_test = train_test_split(
    X,
    Y,
    test_size=0.2,
    random_state=42,
    stratify=Y
)

#---------------------------------------------------
# Step 4 : Scale the Features
#---------------------------------------------------

# Fit the scaler only on training data to avoid data leakage.
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

#---------------------------------------------------
# Step 5.1 : Create the Base Model
#---------------------------------------------------

# Decision Tree is used as the base estimator for Bagging.
base_model = DecisionTreeClassifier(random_state=42)

#---------------------------------------------------
# Step 5.2 : Create the Bagging Model
#---------------------------------------------------

# Bagging trains multiple estimators on bootstrap samples.
model = BaggingClassifier(
    estimator=base_model,
    n_estimators=10,
    random_state=42
)

#---------------------------------------------------
# Step 6 : Train the Model
#---------------------------------------------------

model = model.fit(X_train, Y_train)

#---------------------------------------------------
# Step 7 : Test the Model
#---------------------------------------------------

Y_pred = model.predict(X_test)

#---------------------------------------------------
# Step 8 : Evaluate the Model
#---------------------------------------------------

print("Accuracy : ", accuracy_score(Y_test, Y_pred))

print("Classification Report : ")
print(classification_report(Y_test, Y_pred, target_names=["Malignant", "Benign"]))

print("Confusion Matrix : ")
print(confusion_matrix(Y_test, Y_pred))
