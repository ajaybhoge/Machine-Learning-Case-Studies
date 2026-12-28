import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler


def MarvellousClassifier(DataPath):
    """
    Load the wine dataset, train KNN models for different K values,
    evaluate their accuracy, and save an accuracy comparison graph.
    """

    border = "-" * 40

    ################################################
    # Step 1 : Load the dataset from CSV file
    ################################################
    print(border)
    print("Step 1 : Load the dataset from CSV file")
    print(border)

    df = pd.read_csv(DataPath)

    print(border)
    print("Some entries from dataset : ")
    print(df.head())
    print(border)

    ###############################################
    # Step 2 : Clean the Dataset
    ###############################################
    print(border)
    print("Step 2 : Clean the Dataset")
    print(border)

    # Remove rows containing missing values.
    df.dropna(inplace=True)

    print("Shape of dataset : ", df.shape)
    print("Total records : ", df.shape[0])
    print("Total Columns : ", df.shape[1])
    print(border)

    ###############################################
    # Step 3 : Separate Independent and Dependent variables
    ###############################################
    print(border)
    print("Step 3 : Separate Independent and Dependent variables")
    print(border)

    # Use all columns except Class as input features.
    X = df.drop(columns=["Class"])

    # Class is the target variable to be predicted.
    Y = df["Class"]

    print("Shape of X : ", X.shape)
    print("Shape of Y : ", Y.shape)

    print(border)
    print("Input Columns : ", X.columns.tolist())
    print("Output Column : Class")
    print(border)

    ###############################################
    # Step 4 : Split the Dataset for Training and Testing
    ###############################################
    print(border)
    print("Step 4 : Split the Dataset for Training and Testing")
    print(border)

    # Keep the class distribution consistent in both datasets.
    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=0.2, random_state=42, stratify=Y
    )

    print(border)
    print("Details of Training and Testing Data")
    print("Shape of X_train : ", X_train.shape)
    print("Shape of X_test : ", X_test.shape)
    print("Shape of Y_train : ", Y_train.shape)
    print("Shape of Y_test : ", Y_test.shape)
    print(border)

    ###############################################
    # Step 5 : Feature Scaling
    ###############################################
    print(border)
    print("Step 5 : Feature Scaling")
    print(border)

    scalar = StandardScaler()

    # Fit the scaler only on training data.
    X_train_scaled = scalar.fit_transform(X_train)

    # Apply the same scaling parameters to testing data.
    X_test_scaled = scalar.transform(X_test)

    print("Feature Scaling Done")
    print(border)

    ###############################################
    # Step 6 : Hyperparameter Tuning
    ###############################################
    print(border)
    print("Step 6 : Hyperparameter Tuning")
    print(border)

    accuracy_scores = []
    K_values = range(1, 21)

    # Train and evaluate a KNN model for each K value.
    for k in K_values:
        model = KNeighborsClassifier(n_neighbors=k)
        model = model.fit(X_train_scaled, Y_train)

        Y_pred = model.predict(X_test_scaled)
        accuracy = accuracy_score(Y_test, Y_pred)
        accuracy_scores.append(accuracy)

    print("Accuracy Report : ")

    for k, score in zip(K_values, accuracy_scores):
        print(f"K = {k} : Accuracy = {score:.4f}")

    # Display the K value(s) with the highest test accuracy.
    best_accuracy = max(accuracy_scores)
    best_k_values = [
        k for k, score in zip(K_values, accuracy_scores)
        if score == best_accuracy
    ]

    print("Best Accuracy : ", best_accuracy)
    print("K Value(s) with Best Accuracy : ", best_k_values)
    print(border)

    ###############################################
    # Graphical Representation
    ###############################################
    print(border)
    print("Graphical Representation")
    print(border)

    # Create the output directory if it does not already exist.
    os.makedirs("outputs", exist_ok=True)

    plt.figure(figsize=(8, 5))
    plt.plot(K_values, accuracy_scores, marker="o")
    plt.title("K Values VS Accuracy")
    plt.xlabel("Value of K")
    plt.ylabel("Accuracy")
    plt.grid(True)
    plt.xticks(list(K_values))
    plt.tight_layout()

    # Save the graph in the outputs directory.
    plt.savefig("outputs/wine_knn_prediction.png")
    plt.close()

    print("Graph saved at : outputs/wine_knn_prediction.png")


def main():
    # CSV file should be present in the project directory.
    MarvellousClassifier("WinePredictor.csv")


if __name__ == "__main__":
    main()
