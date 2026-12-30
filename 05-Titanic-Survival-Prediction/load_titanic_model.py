"""
Load a saved Titanic Logistic Regression model and predict passenger survival.

The input feature names and order are taken from the saved model to ensure
that prediction data matches the model's training input.
"""

from pathlib import Path

import joblib
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "artifacts" / "titanic_logistic_regression.pkl"


# ---------------------------------------------------------------------------
# Function Name : load_model
# Description   : Load a previously trained model from a Joblib .pkl file.
# Input         : Model file path.
# Output        : Loaded model.
# ---------------------------------------------------------------------------
def load_model(filename):
    """Load and return the serialized Logistic Regression model."""
    if not Path(filename).is_file():
        raise FileNotFoundError(
            f"Trained model not found: {filename}\n"
            "Run logistic_regression.py first to train and save the model."
        )

    model = joblib.load(filename)

    print("\nModel loaded successfully.")
    print("\nExpected input features:")
    print(list(model.feature_names_in_))

    return model


# ---------------------------------------------------------------------------
# Function Name : predict_passenger
# Description   : Collect passenger details, prepare the input DataFrame,
#                 and predict whether the passenger survived.
# Input         : Loaded model.
# Output        : Predicted survival class (0 or 1).
# ---------------------------------------------------------------------------
def predict_passenger(model):
    """Get passenger details and make a survival prediction."""
    print("\nEnter Passenger Information")
    print("---------------------------")

    pclass = int(input("Passenger class (1, 2 or 3): "))
    sex = int(input("Sex (0 or 1, as encoded in the dataset): "))
    age = float(input("Age: "))
    sibsp = int(input("Number of siblings/spouses aboard (sibsp): "))
    parch = int(input("Number of parents/children aboard (Parch): "))
    fare = float(input("Ticket fare: "))
    embarked = int(input("Embarked category code (0, 1 or 2): "))

    # Validate categorical values against the encoding used by the dataset.
    if pclass not in (1, 2, 3):
        raise ValueError("Passenger class must be 1, 2 or 3.")
    if sex not in (0, 1):
        raise ValueError("Sex must be 0 or 1, matching the dataset encoding.")
    if embarked not in (0, 1, 2):
        raise ValueError("Embarked must be category code 0, 1 or 2.")
    if age < 0 or fare < 0 or sibsp < 0 or parch < 0:
        raise ValueError("Age, fare and family counts cannot be negative.")

    # Recreate the one-hot encoded Embarked columns used during training.
    passenger = pd.DataFrame(
        [{
            "Age": age,
            "Fare": fare,
            "Sex": sex,
            "sibsp": sibsp,
            "Parch": parch,
            "Pclass": pclass,
            "Embarked_1.0": 1 if embarked == 1 else 0,
            "Embarked_2.0": 1 if embarked == 2 else 0,
        }]
    )

    # Match the exact feature order stored by the trained model.
    expected_features = list(model.feature_names_in_)
    passenger = passenger.reindex(columns=expected_features, fill_value=0)

    prediction = int(model.predict(passenger)[0])

    print("\nPrediction Result")
    print("-----------------")
    if prediction == 1:
        print("The passenger is predicted to have survived.")
    else:
        print("The passenger is predicted not to have survived.")

    print(f"Predicted class: {prediction}")
    return prediction


# ---------------------------------------------------------------------------
# Function Name : main
# Description   : Load the saved model and start passenger prediction.
# Input         : None.
# Output        : None.
# ---------------------------------------------------------------------------
def main():
    model = load_model(MODEL_PATH)
    predict_passenger(model)


if __name__ == "__main__":
    main()
