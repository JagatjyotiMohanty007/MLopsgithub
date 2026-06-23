import os
import joblib
import numpy as np

MODEL_PATH = "models/model.pkl"


def test_model_exists():
    """Check if model file exists"""
    assert os.path.exists(MODEL_PATH), \
        f"Model file not found at {MODEL_PATH}"


def test_model_loads():
    """Check if model loads successfully"""
    model = joblib.load(MODEL_PATH)
    assert model is not None


def test_model_prediction():
    """Check if model can predict"""

    model = joblib.load(MODEL_PATH)

    sample = np.array([
        [5.1, 3.5, 1.4, 0.2]
    ])

    prediction = model.predict(sample)

    assert len(prediction) == 1
    assert prediction[0] in [0, 1, 2]