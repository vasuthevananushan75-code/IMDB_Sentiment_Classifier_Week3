# IMDB Sentiment Classifier – Week 3

## NeuroNLP – Sentiment Intelligence Studio

### Project Overview

NeuroNLP is an interactive Machine Learning and Natural Language Processing (NLP) application developed using Python and Streamlit.

The application analyzes movie and product reviews and predicts whether the sentiment is Positive or Negative.

Week 3 focuses on building a user-friendly web application that allows users to analyze individual reviews and multiple reviews through CSV file uploads.

## Project Objectives

- Develop an interactive sentiment analysis web application.
- Predict sentiment for individual reviews.
- Analyze multiple reviews using CSV uploads.
- Display prediction confidence scores.
- Visualize sentiment distribution.
- Provide downloadable prediction results.
- Implement input validation and error handling.
- Create an easy-to-use interface for users.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Matplotlib
- Seaborn
- Joblib
- Machine Learning
- Natural Language Processing (NLP)

## Machine Learning Model

The application uses the trained sentiment analysis pipeline developed during Week 2.

**Model Details:**

| Component | Description |
|---|---|
| Algorithm | Logistic Regression |
| Feature Extraction | TF-IDF |
| Text Features | Unigrams and Bigrams |
| Model File | `sentiment_pipeline.joblib` |
| Prediction Classes | Positive / Negative |

The trained pipeline processes raw review text and generates sentiment predictions.

## Application Features

### 1. Single Review Analysis

Users can enter an individual movie or product review into the text area.

The application:

- Accepts user review text.
- Validates the input.
- Processes the review using the trained ML pipeline.
- Predicts Positive or Negative sentiment.
- Displays prediction confidence scores.
- Provides clear prediction results.

### 2. Batch CSV Analysis

Users can upload a CSV file containing multiple reviews.

The application:

- Supports CSV file uploads.
- Detects available review columns.
- Allows users to select the review column.
- Processes multiple reviews.
- Handles blank rows.
- Excludes empty reviews from analysis.
- Generates predictions for each valid review.
- Displays the results in a table.

### 3. Analysis Summary

The application displays:

- Total valid reviews.
- Number of Positive reviews.
- Number of Negative reviews.
- Prediction results.
- Confidence scores.

### 4. Sentiment Distribution

A visualization displays the distribution of Positive and Negative predictions in the uploaded dataset.

This helps users understand the overall sentiment pattern.

### 5. Download Results

Users can download the batch sentiment analysis results as a CSV file.

The downloaded file contains:

- Original reviews.
- Predicted sentiments.
- Confidence scores.

## Validation and Testing

The following validation tests were performed:

| Test Case | Expected Result | Status |
|---|---|---|
| Empty review | Display validation message | Passed |
| Short review | Process review | Passed |
| Valid review | Generate prediction | Passed |
| Batch CSV upload | Process uploaded file | Passed |
| 20 sample reviews | Generate predictions | Passed |
| Empty CSV | Display validation message | Passed |
| Invalid file type | Reject unsupported file | Passed |
| Blank rows | Handle empty rows | Passed |
| CSV