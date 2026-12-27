"""Iris Flower Classification using a Decision Tree Classifier.

This script loads the Iris dataset from Scikit-learn, trains a decision
tree model, evaluates its accuracy on a test set, and saves a visualization
of the trained decision tree in the outputs directory.
"""

# from pathlib import 
import os

import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree


def main():
    """Train, evaluate, and visualize the Iris Decision Tree model."""

    # Load the Iris dataset provided by Scikit-learn.
    iris_data = load_iris()
    X = iris_data.data
    y = iris_data.target

    # Split the dataset into training and testing sets (50% each).
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.5,
        random_state=42
    )

    # Create and train the Decision Tree classification model.
    model = DecisionTreeClassifier(random_state=42)
    model.fit(X_train, y_train)

    # Predict the flower classes for the test dataset.
    y_pred = model.predict(X_test)

    # Evaluate the model using accuracy and a classification report.
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Model Accuracy: {accuracy * 100:.2f}%")
    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=iris_data.target_names,
            zero_division=0
        )
    )

    # Create the outputs directory if it does not already exist.
    # project_dir = Path(__file__).resolve().parent
    # output_dir = project_dir / "outputs"
    # output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Create the folder safely
    os.makedirs("outputs", exist_ok=True)

    # Plot the trained decision tree with feature and class names.
    plt.figure(figsize=(16, 10))
    plot_tree(
        model,
        filled=True,
        rounded=True,
        feature_names=iris_data.feature_names,
        class_names=iris_data.target_names,
        fontsize=9
    )
    plt.title("Iris Flower Classification - Decision Tree", fontsize=16)
    plt.tight_layout()

    # Save the visualization as a high-resolution PNG image.
    # image_path = output_dir / "iris_decision_tree_classifier.png"
    
    image_path = "outputs/iris_decision_tree_classifier.png"
    plt.savefig(image_path, dpi=300, bbox_inches="tight")
    print(f"Decision tree visualization saved to: {image_path}")

    # Display the decision tree visualization.
    plt.show()


if __name__ == "__main__":
    main()
