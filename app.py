from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
import os

app = Flask(__name__)

# Load trained SIGNBRIDGE AI model
MODEL_PATH = "signbridge_model.pkl"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "signbridge_model.pkl not found. Train the model first."
    )

model = joblib.load(MODEL_PATH)

# Get the exact feature names used during training
FEATURE_COLUMNS = list(model.feature_names_in_)

print("SIGNBRIDGE AI model loaded successfully!")
print("Expected features:", len(FEATURE_COLUMNS))


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    try:
        data = request.get_json()

        if not data or "landmarks" not in data:
            return jsonify({
                "error": "Landmarks not received"
            }), 400

        landmarks = data["landmarks"]

        if len(landmarks) != len(FEATURE_COLUMNS):
            return jsonify({
                "error": "Invalid landmark count"
            }), 400

        # Convert landmarks into the same format as training data
        input_data = pd.DataFrame(
            [landmarks],
            columns=FEATURE_COLUMNS
        )

        # Predict hand sign
        prediction = model.predict(input_data)[0]

        return jsonify({
            "prediction": str(prediction)
        })

    except Exception as error:
        print("Prediction error:", error)

        return jsonify({
            "error": "Prediction failed"
        }), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)