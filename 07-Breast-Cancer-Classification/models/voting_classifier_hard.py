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
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import VotingClassifier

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
# Step 5.1 : Create the Individual Models
#---------------------------------------------------

model_log = LogisticRegression(max_iter=1000)
model_det = DecisionTreeClassifier(random_state=42)
model_knn = KNeighborsClassifier(n_neighbors=5)

#---------------------------------------------------
# Step 5.2 : Create the Voting Model
#---------------------------------------------------

# Hard voting selects the class receiving the most individual votes.
model = VotingClassifier(
    estimators=[
        ("logistic", model_log),
        ("decision_tree", model_det),
        ("knn", model_knn)
    ],
    voting="hard"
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
