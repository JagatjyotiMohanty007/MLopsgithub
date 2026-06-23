import pandas as pd
import joblib
import os

from sklearn.ensemble import RandomForestClassifier

import mlflow
import mlflow.sklearn

def train():

    X_train = pd.read_csv(
        "data/processed/X_train.csv"
    )

    y_train = pd.read_csv(
        "data/processed/y_train.csv"
    )

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    with mlflow.start_run():

        model.fit(
            X_train,
            y_train.values.ravel()
        )

        mlflow.log_param(
            "n_estimators",
            100
        )

        os.makedirs(
            "models",
            exist_ok=True
        )

        joblib.dump(
            model,
            "models/model.pkl"
        )

        mlflow.sklearn.log_model(
            model,
            "model"
        )

    print("Training completed")


if __name__ == "__main__":
    train()