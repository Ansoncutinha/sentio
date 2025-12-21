import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# 1️⃣ LOAD CSV
df = pd.read_csv("emotions.csv")

# 2️⃣ CHECK EMOTIONS (ADD THIS PART)
print("Emotion count:")
print(df['emotion'].value_counts())

print("\nUnique emotions:")
print(df['emotion'].unique())

# 3️⃣ ENCODE LABELS (ADD THIS PART)
le = LabelEncoder()
y = le.fit_transform(df['emotion'])

print("\nClasses learned by model:")
print(le.classes_)

# 4️⃣ TEXT VECTOR
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df['text'])

# 5️⃣ TRAIN TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 6️⃣ TRAIN MODEL
model = MultinomialNB()
model.fit(X_train, y_train)

# 7️⃣ TEST OUTPUT
y_pred = model.predict(X_test)
print("\nModel Report:")
print(classification_report(y_test, y_pred, target_names=le.classes_))
