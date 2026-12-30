# Mall Customer Segmentation

## Overview

This case study demonstrates customer segmentation using the **K-Means Clustering** algorithm. The model groups mall customers based on two selected attributes: annual income and spending score.

The Elbow Method is used to examine different numbers of clusters and help select a suitable cluster count.

## Objective

- Understand the customer segmentation problem.
- Load and inspect the mall customer dataset.
- Select relevant features for clustering.
- Scale the selected features using `StandardScaler`.
- Apply the Elbow Method to calculate Within-Cluster Sum of Squares (WCSS).
- Build a K-Means clustering model and assign cluster labels to customers.

## Technologies Used

- Python
- Pandas
- Matplotlib
- Scikit-learn

## Algorithm Implemented

| No. | Algorithm | Implementation |
| --- | --- | --- |
| 1 | K-Means Clustering | `mall_customers_kmeans.py` |

## Dataset Information

**Dataset file:** `Mall_Customers.csv`

The supplied dataset contains **100 customer records** and the following columns:

| Column | Description | Used for Clustering |
| --- | --- | --- |
| `CustomerID` | Unique customer identifier | No |
| `Age` | Customer age | No |
| `AnnualIncome` | Customer's annual income | Yes |
| `SpendingScore` | Customer spending score | Yes |

The model uses `AnnualIncome` and `SpendingScore` as input features. `CustomerID` and `Age` are retained in the original DataFrame but are not used to form the clusters.

The supplied CSV contains no missing values.

## Repository Structure

```text
06-Mall-Customer-Segmentation/
│
├── README.md
├── Mall_Customers.csv
├── mall_customers_kmeans.py
│
└── outputs/
    └── Elbow_Method_Analysis.png
```

## Workflow

### 1. Load the Dataset

- Read `Mall_Customers.csv` using Pandas.
- Display the first few records.
- Check the dataset for missing values.

### 2. Feature Selection

Select the following two features:

- `AnnualIncome`
- `SpendingScore`

These attributes are used to group customers according to income and spending behaviour.

### 3. Feature Scaling

- Apply `StandardScaler` to the selected features.
- Transform the values to a comparable scale before clustering.

### 4. Elbow Method

- Fit K-Means models for cluster counts from 1 to 10.
- Calculate the Within-Cluster Sum of Squares (WCSS) for each model.
- Print the WCSS values.
- Plot the WCSS values against the number of clusters.

### 5. Final K-Means Model

- Select **5 clusters** based on the elbow curve.
- Train the final K-Means model with `random_state=42` and `n_init=10`.
- Assign a cluster label to each customer.
- Add the labels to the original DataFrame in a column named `Cluster`.

## Model Configuration

| Parameter | Value |
| --- | --- |
| Algorithm | K-Means |
| Input Features | `AnnualIncome`, `SpendingScore` |
| Cluster Count (`n_clusters`) | 5 |
| `random_state` | 42 |
| `n_init` | 10 |
| Elbow Method Range | 1 to 10 clusters |

The selected cluster count is based on visual inspection of the generated elbow curve. It is a modelling choice for this case study, rather than a separately measured prediction accuracy.

## Installation

Install the required Python packages:

```bash
pip install pandas matplotlib scikit-learn
```

## Running the Project

Make sure `Mall_Customers.csv` is in the project directory.

Run the program from the project directory:

```bash
python mall_customers_kmeans.py
```

The program will:

1. Load and inspect the dataset.
2. Display missing-value information and selected features.
3. Scale the input features.
4. Calculate and print WCSS values for 1 to 10 clusters.
5. Generate the Elbow Method plot.
6. Fit the final K-Means model with 5 clusters.
7. Display the dataset with the assigned cluster labels.

## Output

The Elbow Method visualization is saved in the `outputs/` directory:

```text
outputs/Elbow_Method_Analysis.png
```

The program also prints the WCSS values and the customer records with their assigned `Cluster` labels in the terminal.

## Model Evaluation

K-Means is an **unsupervised clustering algorithm**, so this implementation does not use target labels or classification accuracy.

The Elbow Method and WCSS are used to help inspect the clustering configuration. The resulting cluster labels indicate the group assigned to each customer.

## Learning Outcomes

- Understanding unsupervised machine learning.
- Understanding customer segmentation.
- Applying K-Means clustering.
- Understanding the importance of feature scaling.
- Using the Elbow Method to examine a suitable number of clusters.
- Interpreting WCSS values and cluster assignments.

## Author

**Ajay Rajendra Bhoge**

GitHub: [AjayBhoge](https://github.com/ajaybhoge)
