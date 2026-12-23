# IMDB Movie Review Sentiment Classifier

## Project Overview
A Machine Learning project that classifies movie reviews as Positive or Negative.

## Dataset
- IMDB Dataset of 50K Movie Reviews
- Total reviews: 50,000
- Positive: 25,000
- Negative: 25,000

## Technologies
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn

## Methodology
1. Data loading and exploration
2. Text cleaning
3. Label encoding
4. Train-test split (80:20)
5. CountVectorizer (10,000 features)
6. Logistic Regression
7. Model evaluation

## Model Performance
Test Accuracy: 87.55%

## Custom Predictions
The model was tested with five custom sentences.
It correctly classified four types of straightforward examples but incorrectly classified "The movie was not bad at all" as Negative.

## Limitation
The model has difficulty understanding negation and contextual meaning.

## How to Run
Install dependencies:

pip install -r requirements.txt

Download the dataset from Kaggle and place it inside the data folder.

Run:

python sentiment_classifier.py

## Dataset Source
https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews
