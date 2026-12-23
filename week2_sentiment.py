
# ==========================================
# SKILLME WEEK 2
# BETTER FEATURES AND HONEST EVALUATION
# ==========================================

import pandas as pd
import re
import string
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# ==========================================
# 1. LOAD DATASET
# ==========================================

print("\nLoading IMDB Dataset...")

df = pd.read_csv("data/IMDB Dataset.csv")

print("Total Reviews:", len(df))


# ==========================================
# 2. CLEAN TEXT
# ==========================================

def clean_text(text):

    text = text.lower()

    # Remove HTML tags
    text = re.sub(r"<.*?>", "", text)

    # Remove punctuation
    text = text.translate(
        str.maketrans("", "", string.punctuation)
    )

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


# ==========================================
# 3. CONVERT LABELS
# ==========================================

df["sentiment_label"] = df["sentiment"].map({
    "positive": 1,
    "negative": 0
})


# ==========================================
# 4. TRAIN TEST SPLIT
# SAME AS WEEK 1
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    df["review"],
    df["sentiment_label"],
    test_size=0.2,
    random_state=42
)

print("\nTraining Reviews:", len(X_train))
print("Testing Reviews:", len(X_test))


# ==========================================
# 5. CREATE THREE MODEL VARIATIONS
# ==========================================

models = {

    "TF-IDF Unigrams + Logistic Regression":

    make_pipeline(
        TfidfVectorizer(
            preprocessor=clean_text,
            ngram_range=(1, 1),
            max_features=50000,
            min_df=2
        ),
        LogisticRegression(max_iter=1000)
    ),


    "TF-IDF Unigrams + Bigrams + Logistic Regression":

    make_pipeline(
        TfidfVectorizer(
            preprocessor=clean_text,
            ngram_range=(1, 2),
            max_features=50000,
            min_df=2
        ),
        LogisticRegression(max_iter=1000)
    ),


    "TF-IDF + Multinomial Naive Bayes":

    make_pipeline(
        TfidfVectorizer(
            preprocessor=clean_text,
            ngram_range=(1, 2),
            max_features=50000,
            min_df=2
        ),
        MultinomialNB()
    )
}


# ==========================================
# 6. TRAIN AND EVALUATE MODELS
# ==========================================

results = []

trained_models = {}

for name, pipeline in models.items():

    print("\nTraining Model:", name)

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test, predictions
    )

    recall = recall_score(
        y_test, predictions
    )

    f1 = f1_score(
        y_test, predictions
    )

    results.append({

        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1

    })

    trained_models[name] = pipeline

    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))


# ==========================================
# 7. MODEL COMPARISON
# ==========================================

results_df = pd.DataFrame(results)

print("\n========== MODEL COMPARISON ==========")

print(results_df.to_string(index=False))

results_df.to_csv(
    "week2_model_comparison.csv",
    index=False
)


# ==========================================
# 8. SELECT BEST MODEL
# ==========================================

best_index = results_df["F1 Score"].idxmax()

best_name = results_df.loc[
    best_index, "Model"
]

best_pipeline = trained_models[best_name]

print("\nBEST MODEL:", best_name)


# ==========================================
# 9. BEST MODEL PREDICTIONS
# ==========================================

best_predictions = best_pipeline.predict(X_test)


# ==========================================
# 10. CLASSIFICATION REPORT
# ==========================================

print("\n========== CLASSIFICATION REPORT ==========")

print(classification_report(
    y_test,
    best_predictions,
    target_names=["Negative", "Positive"]
))


# ==========================================
# 11. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_test,
    best_predictions
)

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Negative", "Positive"],
    yticklabels=["Negative", "Positive"]
)

plt.title("Best Model - Confusion Matrix")

plt.xlabel("Predicted Sentiment")

plt.ylabel("Actual Sentiment")

plt.tight_layout()

plt.savefig(
    "week2_confusion_matrix.png",
    dpi=300
)

plt.show()


# ==========================================
# 12. EXTRACT IMPORTANT WORDS
# ==========================================

tfidf = best_pipeline.named_steps[
    "tfidfvectorizer"
]

model = best_pipeline.steps[-1][1]

feature_names = tfidf.get_feature_names_out()

if hasattr(model, "coef_"):

    scores = model.coef_[0]

else:

    scores = (
        model.feature_log_prob_[1]
        - model.feature_log_prob_[0]
    )


# Top 15 positive words

top_positive_indices = scores.argsort()[-15:][::-1]


# Top 15 negative words

top_negative_indices = scores.argsort()[:15]


positive_words = [
    (feature_names[i], scores[i])
    for i in top_positive_indices
]

negative_words = [
    (feature_names[i], scores[i])
    for i in top_negative_indices
]


print("\n========== TOP 15 POSITIVE WORDS ==========")

for word, score in positive_words:

    print(word, round(score, 4))


print("\n========== TOP 15 NEGATIVE WORDS ==========")

for word, score in negative_words:

    print(word, round(score, 4))


# ==========================================
# 13. PLOT TOP WORDS
# ==========================================

word_labels = (

    [word for word, score in negative_words[::-1]]

    +

    [word for word, score in positive_words[::-1]]

)

word_scores = (

    [score for word, score in negative_words[::-1]]

    +

    [score for word, score in positive_words[::-1]]

)


plt.figure(figsize=(11, 10))

plt.barh(
    word_labels,
    word_scores
)

plt.axvline(
    0,
    color="black",
    linewidth=0.8
)

plt.title("Top 15 Positive and Negative Words")

plt.xlabel("Model Coefficient / Feature Score")

plt.tight_layout()

plt.savefig(
    "week2_top_words.png",
    dpi=300
)

plt.show()


# ==========================================
# 14. INSPECT FIVE WRONG PREDICTIONS
# ==========================================

wrong_reviews = pd.DataFrame({

    "Review": X_test,
    "Actual": y_test,
    "Predicted": best_predictions

})

wrong_reviews = wrong_reviews[
    wrong_reviews["Actual"] != wrong_reviews["Predicted"]
]


print("\n========== FIVE INCORRECT PREDICTIONS ==========")

for index, row in wrong_reviews.head(5).iterrows():

    print("\nReview:", row["Review"][:1000])

    print("Actual:", row["Actual"])

    print("Predicted:", row["Predicted"])


wrong_reviews.head(5).to_csv(
    "week2_wrong_predictions.csv",
    index=False
)


# ==========================================
# 15. SAVE COMPLETE PIPELINE
# ==========================================

joblib.dump(
    best_pipeline,
    "sentiment_pipeline.joblib"
)

print("\nPipeline saved successfully!")


# ==========================================
# 16. RELOAD PIPELINE
# ==========================================

loaded_pipeline = joblib.load(
    "sentiment_pipeline.joblib"
)

print("Pipeline loaded successfully!")


# ==========================================
# 17. TEST RELOADED PIPELINE
# ==========================================

test_reviews = [

    "This movie was absolutely fantastic",

    "I hated this movie, it was terrible",

    "The acting was brilliant and beautiful",

    "This is the worst film I have ever watched",

    "The movie was not bad at all"

]


print("\n========== RELOADED PIPELINE TEST ==========")

for review in test_reviews:

    prediction = loaded_pipeline.predict([review])[0]

    sentiment = (
        "Positive"
        if prediction == 1
        else "Negative"
    )

    print("\nReview:", review)

    print("Prediction:", sentiment)


# ==========================================
# 18. FINAL MESSAGE
# ==========================================

print("\n====================================")

print("WEEK 2 PROJECT COMPLETED SUCCESSFULLY!")

print("====================================")
