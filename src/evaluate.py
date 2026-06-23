import pandas as pd
import joblib

from sklearn.metrics import accuracy_score

def evaluate():

    X_test = pd.read_csv(
        "data/processed/X_test.csv"
    )

    y_test = pd.read_csv(
        "data/processed/y_test.csv"
    )

    model = joblib.load(
        "models/model.pkl"
    )

    predictions = model.predict(
        X_test
    )

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    print(
        f"Accuracy: {accuracy:.4f}"
    )

if __name__ == "__main__":
    evaluate()