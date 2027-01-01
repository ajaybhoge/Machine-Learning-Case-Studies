"""
Question 8:
Write a single structured Python program that performs:
1. Dataset loading
2. Data analysis
3. Visualization
4. Train-test split
5. Model training
6. Prediction
7. Accuracy calculation
8. Confusion matrix generation
9. Final conclusion
"""

# Import the required libraries.
# Use the non-interactive backend so plots can be saved without opening a window.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay


# Get the project directory and create the outputs folder if it does not exist.
PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


# Load the student performance dataset from the project directory.
def LoadDataset():
    DataFrame = pd.read_csv(PROJECT_DIR / "student_performance_ml.csv")
    return DataFrame


# Display basic information and the distribution of pass/fail results.
def AnalyzeData(DataFrame):
    print("Shape:", DataFrame.shape)
    print(DataFrame.describe())
    print("Pass/Fail counts:\\n", DataFrame["FinalResult"].value_counts())


# Visualize the number of students in each result category and save the plot.
def VisualizeData(DataFrame):
    DataFrame["FinalResult"].value_counts().sort_index().plot(kind="bar")
    plt.title("Pass vs Fail Distribution")
    plt.xlabel("FinalResult (0 = Fail, 1 = Pass)")
    plt.ylabel("Number of Students")
    plt.xticks(ticks=[0, 1], labels=["Fail (0)", "Pass (1)"], rotation=0)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "pass_fail_dist.png")
    plt.close()


# Select the input features and target, then divide the data into training and testing sets.
def SplitData(DataFrame):
    Features = ["StudyHours", "Attendance", "PreviousScore", "AssignmentsCompleted", "SleepHours"]
    X = DataFrame[Features]
    y = DataFrame["FinalResult"]

    # Keep 30% of the data for testing and use a fixed random state for reproducibility.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )
    return X_train, X_test, y_train, y_test


# Create and train the Decision Tree classification model.
def TrainModel(X_train, y_train):
    model = DecisionTreeClassifier(random_state=42)
    model.fit(X_train, y_train)
    return model


# Predict pass/fail results for the test data.
def PredictResult(Model, X_test):
    return Model.predict(X_test)


# Calculate the model's accuracy by comparing actual and predicted results.
def CalculateAccuracy(Actual, Predicted):
    return accuracy_score(Actual, Predicted)


# Generate, display, and save the confusion matrix.
def ShowConfusionMatrix(Actual, Predicted):
    cm = confusion_matrix(Actual, Predicted, labels=[0, 1])
    print("Confusion Matrix:\\n", cm)

    ConfusionMatrixDisplay(
        confusion_matrix=cm, display_labels=["Fail", "Pass"]
    ).plot()
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "confusion_matrix_full.png")
    plt.close()


# Print a conclusion based on the measured test accuracy.
def FinalConclusion(Accuracy):
    print(
        "Conclusion: The Decision Tree model predicts student pass/fail results "
        f"with {Accuracy * 100:.2f}% accuracy on the test dataset."
    )


# Run all project steps in the required order.
def main():
    print("----- Decision Tree : Student Performance -----")

    df = LoadDataset()
    AnalyzeData(df)
    VisualizeData(df)
    X_train, X_test, y_train, y_test = SplitData(df)
    model = TrainModel(X_train, y_train)
    y_pred = PredictResult(model, X_test)
    acc = CalculateAccuracy(y_test, y_pred)
    print(f"Accuracy: {acc * 100:.2f}%")
    ShowConfusionMatrix(y_test, y_pred)
    FinalConclusion(acc)


# Start the program when this file is executed directly.
if __name__ == "__main__":
    main()
