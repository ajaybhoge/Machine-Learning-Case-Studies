"""
Mall Customer Segmentation using K-Means Clustering

This program groups mall customers based on their annual income and
spending score. The Elbow Method is used to examine suitable cluster
counts before fitting the final K-Means model.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans


def main():
    # Step 1: Load the dataset
    df = pd.read_csv("Mall_Customers.csv")

    print("Dataset loaded successfully")
    print(df.head())

    # Check for missing values in each column
    print("\nMissing Values:")
    print(df.isnull().sum())

    # Step 2: Feature Selection
    # Use AnnualIncome and SpendingScore to segment customers.
    # CustomerID and Age are not used for this clustering analysis.
    X = df[["AnnualIncome", "SpendingScore"]]

    print("\nSelected Features:")
    print(X.head())

    # Step 3: Scale the Data
    # Standardization puts both features on a comparable scale.
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    print("\nScaled Data:")
    print(X_scaled[:5])

    # Step 4: Apply the Elbow Method
    # Calculate Within-Cluster Sum of Squares (WCSS) for k = 1 to 10.
    WCSS = []

    for k in range(1, 11):
        model = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

        model.fit(X_scaled)
        WCSS.append(model.inertia_)

    print("\nValues of WCSS:")

    for i in range(len(WCSS)):
        print(f"{i + 1}: {WCSS[i]}")

    # Step 5: Visualize the Elbow Method
    # Create the output directory if it does not already exist.
    os.makedirs("outputs", exist_ok=True)

    plt.figure(figsize=(8, 5))
    plt.plot(range(1, 11), WCSS, marker="o")
    plt.xlabel("Number of Clusters (k)")
    plt.ylabel("WCSS")
    plt.title("Elbow Method Analysis")
    plt.xticks(range(1, 11))
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("outputs/Elbow_Method_Analysis.png")
    plt.show()
    plt.close()

    # Step 6: Train the Final K-Means Model
    # The elbow curve indicates that 5 clusters are a reasonable choice.
    # Keep this value explicit so it is not affected by the previous loop.
    optimal_k = 5

    model = KMeans(
        n_clusters=optimal_k,
        random_state=42,
        n_init=10
    )

    clusters = model.fit_predict(X_scaled)

    # Add the assigned cluster number to the original dataset.
    df["Cluster"] = clusters

    print("\nDataset with Cluster Labels:")
    print(df.head(100))


if __name__ == "__main__":
    main()
