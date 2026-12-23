import pandas as pd
import re
import string
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load dataset
df = pd.read_csv("data/IMDB Dataset.csv")

# Clean text
def clean_text(text):
    text = text.lower()
    text = re.sub(r"<.*?>", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["cleaned_review"] = df["review"].apply(clean_text)

# Convert labels
df["sentiment_label"] = df["sentiment"].map({
    "positive": 1,
    "negative": 0
})

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    df["cleaned_review"],
    df["sentiment_label"],
    test_size=0.2,
    random_state=42
)

# Vectorization
vectorizer = CountVectorizer(max_features=10000)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train_vec, y_train)

# Evaluation
y_pred = model.predict(X_test_vec)

print("\nMODEL ACCURACY:")
print(round(accuracy_score(y_test, y_pred) * 100, 2), "%")

print("\nCLASSIFICATION REPORT:")
print(classification_report(y_test, y_pred))

print("\nCONFUSION MATRIX:")
print(confusion_matrix(y_test, y_pred))

# Save model
joblib.dump(model, "sentiment_model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

# Prediction function
def predict_sentiment(text):
    cleaned = clean_text(text)
    vectorized = vectorizer.transform([cleaned])
    prediction = model.predict(vectorized)[0]
    return "Positive" if prediction == 1 else "Negative"

# Custom tests
sentences = [
    "This movie was absolutely fantastic",
    "I hated this movie, it was terrible",
    "The acting was brilliant and beautiful",
    "This is the worst film I have ever watched",
    "The movie was not bad at all"
]

print("\nCUSTOM PREDICTIONS:")

for sentence in sentences:
    print("\nReview:", sentence)
    print("Prediction:", predict_sentiment(sentence))

print("\nPROJECT COMPLETED SUCCESSFULLY!")
