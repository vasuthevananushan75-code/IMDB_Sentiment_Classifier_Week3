# IMDB Sentiment Classifier – Week 3

## Project Overview

NeuroNLP is an interactive Machine Learning and Natural Language Processing (NLP) application built using Python and Streamlit.

The application analyzes movie and product reviews and predicts whether the sentiment is Positive or Negative.

Week 3 focuses on developing a user-friendly web application that allows users to analyze individual reviews and multiple reviews through CSV file uploads.

## Project Objectives

- Develop an interactive sentiment analysis web application.
- Predict sentiment for individual movie reviews.
- Analyze multiple reviews using CSV uploads.
- Display prediction confidence scores.
- Visualize sentiment distribution.
- Provide downloadable prediction results.
- Implement input validation and error handling.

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
- Algorithm: Logistic Regression
- Feature Extraction: TF-IDF
- Text Features: Unigrams and Bigrams
- Model File: `sentiment_pipeline.joblib`

## Application Features

### 1. Single Review Analysis

Users can enter an individual movie or product review into the text area.

The application:
- Accepts user review text.
- Validates the input.
- Processes the review using the trained ML pipeline.
- Predicts Positive or Negative sentiment.
- Displays the prediction confidence score.

### 2. Batch CSV Analysis

Users can upload a CSV file containing multiple reviews.

The application:
- Supports CSV file uploads.
- Detects available review columns.
- Allows users to select the review column.
- Processes multiple reviews.
- Handles blank rows.
- Excludes empty reviews from analysis.
- Generates sentiment predictions for each valid review.

### 3. Analysis Summary

The application displays:

- Total valid reviews.
- Number of Positive reviews.
- Number of Negative reviews.
- Prediction results table.
- Confidence scores.

### 4. Sentiment Distribution Chart

A visualization displays the distribution of Positive and Negative predictions in the uploaded dataset.

### 5. Download Results

Users can download the batch sentiment analysis results as a CSV file.

The downloaded