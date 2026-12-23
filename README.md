
# NeuroNLP - Sentiment Analyzer Web App

## Project Overview
An interactive sentiment analysis web application built using Python, Streamlit and Machine Learning.

## Week 3 Features

### Single Review Analysis
- Enter movie or product reviews.
- Predict Positive or Negative sentiment.
- Display prediction confidence.
- Validate empty and short reviews.

### Batch CSV Analysis
- Upload CSV files.
- Select the review column.
- Predict sentiment for multiple reviews.
- Display positive and negative counts.
- Visualize sentiment distribution.
- Download prediction results.

### Error Handling
- Empty text validation.
- Invalid file type detection.
- Empty CSV detection.
- Blank row handling.

## Technologies
- Python
- Streamlit
- Pandas
- Scikit-learn
- Joblib
- Matplotlib

## Machine Learning Pipeline
Uses the trained TF-IDF Unigrams + Bigrams Logistic Regression pipeline from the previous development stage.

## How to Run

Install dependencies:

pip install -r requirements.txt

Run the application:

streamlit run app.py

Open in browser:

http://localhost:8501

## Sample Dataset
sample_reviews.csv contains 20 sample movie reviews for batch testing.

## Project
NeuroNLP - Semantic Text Intelligence & Sentiment Studio

SkillMe Remote Machine Learning Internship - Week 3
