from sklearn.datasets import load_iris
import pandas as pd
import os

def load_data():

    iris = load_iris()

    df = pd.DataFrame(
        iris.data,
        columns=iris.feature_names
    )

    df["target"] = iris.target

    os.makedirs("data/raw", exist_ok=True)

    df.to_csv(
        "data/raw/iris.csv",
        index=False
    )

    print("Data saved successfully")


if __name__ == "__main__":
    load_data()