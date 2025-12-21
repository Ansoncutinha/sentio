from flask import Flask, render_template, request
import pandas as pd
import joblib
import os

app = Flask(__name__)

# Base directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Data directory
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)

# CSV path
CSV_PATH = os.path.join(DATA_DIR, "emotions.csv")

# Load ML model
model = joblib.load(os.path.join(BASE_DIR, "model.pkl"))
vectorizer = joblib.load(os.path.join(BASE_DIR, "vectorizer.pkl"))


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/analyze")
def analyze():
    return render_template("analyze.html")


@app.route("/predict", methods=["POST"])
def predict():
    text = request.form["text"]

    # Predict emotion
    X = vectorizer.transform([text])
    emotion = model.predict(X)[0]

    # Create CSV if not exists
    if not os.path.exists(CSV_PATH):
        df = pd.DataFrame(columns=["text", "emotion"])
    else:
        df = pd.read_csv(CSV_PATH)

    # Append row
    df.loc[len(df)] = [text, emotion]

    # Save CSV
    df.to_csv(CSV_PATH, index=False)

    scores = {
        "joy": 70 if emotion == "joy" else 10,
        "anger": 70 if emotion == "anger" else 10,
        "sadness": 70 if emotion == "sadness" else 10,
        "fear": 70 if emotion == "fear" else 10
    }

    return render_template("result.html", scores=scores)


if __name__ == "__main__":
    app.run(debug=True)
