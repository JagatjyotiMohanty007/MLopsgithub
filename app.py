from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

MODEL_PATH = "models/model.pkl"

model = joblib.load(MODEL_PATH)


@app.route("/")
def home():
    return {
        "message": "ML Model API is running"
    }


@app.route("/predict", methods=["POST"])
def predict():

    try:

        data = request.get_json()

        features = np.array(
            data["features"]
        ).reshape(1, -1)

        prediction = model.predict(features)

        return jsonify({
            "prediction": int(prediction[0])
        })

    except Exception as e:

        return jsonify({
            "error": str(e)
        })


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True
    )