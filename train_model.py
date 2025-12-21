import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import joblib

# Load dataset
df = pd.read_csv("emotions.csv")

# Clean labels
df["emotion"] = df["emotion"].astype(str).str.lower().str.strip()

X = df["text"]
y = df["emotion"]

print("Emotion counts:")
print(y.value_counts())

# Vectorizer
vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    stop_words="english",
    max_features=5000
)

X_vec = vectorizer.fit_transform(X)

# ✅ WORKS IN ALL SKLEARN VERSIONS
model = LogisticRegression(max_iter=2000)

model.fit(X_vec, y)

# Save
joblib.dump(model, "model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("\n✅ Model trained successfully")
print("Emotions:", sorted(y.unique()))
