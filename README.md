# 

# \# IMDB Movie Review Sentiment Classifier

# 

# \## Project Overview

# 

# This project uses Machine Learning and Natural Language Processing (NLP) to classify IMDB movie reviews as Positive or Negative.

# 

# The project was developed in two stages. Week 1 used CountVectorizer and Logistic Regression, while Week 2 improved the model using TF-IDF, n-grams, and different classification algorithms.

# 

# \## Dataset

# 

# \- Dataset: IMDB Dataset of 50K Movie Reviews

# \- Total reviews: 50,000

# \- Positive reviews: 25,000

# \- Negative reviews: 25,000

# 

# \## Technologies Used

# 

# \- Python

# \- Pandas

# \- NumPy

# \- Scikit-learn

# \- Matplotlib

# \- Seaborn

# \- Joblib

# 

# \## Week 1 – Baseline Model

# 

# The first version used:

# 

# 1\. Data loading and exploration

# 2\. Text cleaning

# 3\. Label encoding

# 4\. Train-test split (80:20)

# 5\. CountVectorizer (10,000 features)

# 6\. Logistic Regression

# 7\. Model evaluation

# 

# \*\*Week 1 Test Accuracy: 87.55%\*\*

# 

# \## Week 2 – Better Features and Honest Evaluation

# 

# The second version improved the sentiment classifier using TF-IDF and word-pair features.

# 

# \### Feature Engineering

# 

# \- TF-IDF Vectorization

# \- Unigrams (single words)

# \- Bigrams (two-word combinations)

# \- Maximum features: 50,000

# \- Minimum document frequency: 2

# 

# \### Models Compared

# 

# Three model variations were tested using the same train-test split.

# 

# | Model | Accuracy | Precision | Recall | F1 Score |

# |---|---:|---:|---:|---:|

# | TF-IDF + Logistic Regression | 90.07% | 89.25% | 91.29% | 90.26% |

# | TF-IDF + Bigrams + Logistic Regression | 90.67% | 89.83% | 91.88% | 90.85% |

# | TF-IDF + Multinomial Naive Bayes | 88.09% | 88.05% | 88.35% | 88.20% |

# 

# \### Best Model

# 

# TF-IDF Unigrams + Bigrams + Logistic Regression

# 

# \- Accuracy: 90.67%

# \- Precision: 89.83%

# \- Recall: 91.88%

# \- F1 Score: 90.85%

# 

# The Week 2 best model improved test accuracy by 3.12 percentage points compared with the Week 1 baseline.

# 

# \## Model Evaluation

# 

# \### Precision

# 

# Precision measures how many reviews predicted as positive were actually positive. Higher precision means fewer false positive predictions.

# 

# \### Recall

# 

# Recall measures how many actual positive reviews the model correctly identified. Higher recall means fewer positive reviews were missed.

# 

# \### F1 Score

# 

# F1 score combines precision and recall into a single evaluation metric.

# 

# \## Confusion Matrix

# 

# The confusion matrix shows the correct and incorrect predictions made by the best model.

# 

# !\[Confusion Matrix](week2\_confusion\_matrix.png)

# 

# \## Important Words

# 

# The model coefficients help identify words that influence positive and negative predictions.

# 

# !\[Top Words](week2\_top\_words.png)

# 

# \### Top Positive Words

# 

# \- Great

# \- Excellent

# \- Perfect

# \- Wonderful

# \- Amazing

# \- Brilliant

# 

# \### Top Negative Words

# 

# \- Bad

# \- Worst

# \- Awful

# \- Boring

# \- Terrible

# \- Horrible

# 

# \## Error Analysis

# 

# Five incorrectly classified reviews were examined.

# 

# Some common challenges included:

# 

# \- Sarcasm and irony

# \- Mixed positive and negative opinions

# \- Context-dependent expressions

# \- Complex sentence structures

# 

# The model still has limitations in understanding deeper context and negation.

# 

# \## Saved Machine Learning Pipeline

# 

# The best TF-IDF and Logistic Regression pipeline was saved using Joblib.

# 

# File: `sentiment\_pipeline.joblib`

# 

# The saved pipeline was reloaded and tested with new raw text reviews to confirm that it works correctly.

# 

# \## Project Files

# 

# \- `sentiment\_classifier.py` - Week 1 baseline model

# \- `week2\_sentiment.py` - Week 2 improved model

# \- `sentiment\_model.pkl` - Week 1 trained model

# \- `vectorizer.pkl` - Week 1 vectorizer

# \- `sentiment\_pipeline.joblib` - Complete Week 2 pipeline

# \- `week2\_model\_comparison.csv` - Model comparison results

# \- `week2\_confusion\_matrix.png` - Confusion matrix

# \- `week2\_top\_words.png` - Important words visualization

# \- `week2\_wrong\_predictions.csv` - Incorrect predictions

# 

# \## How to Run

# 

# \### 1. Clone the Repository

# 

# ```bash

# git clone YOUR\_GITHUB\_REPOSITORY\_URL

# ```

# 

# \### 2. Install Dependencies

# 

# ```bash

# pip install -r requirements.txt

# ```

# 

# \### 3. Download Dataset

# 

# Download the IMDB dataset from Kaggle and place `IMDB Dataset.csv` inside the `data` folder.

# 

# \### 4. Run Week 1

# 

# ```bash

# python sentiment\_classifier.py

# ```

# 

# \### 5. Run Week 2

# 

# ```bash

# python week2\_sentiment.py

# ```

# 

# \## Future Improvements

# 

# \- Hyperparameter tuning using GridSearchCV

# \- Better handling of negation and sarcasm

# \- Testing advanced NLP models

# \- Developing a web application for sentiment prediction

# 

# \## Dataset Source

# 

# https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews

# 

# \## Author

# 

# Machine Learning Internship Project - SkillMe

# 

# \*\*Project: NeuroNLP – Semantic Text Intelligence \& Sentiment Studio\*\*



