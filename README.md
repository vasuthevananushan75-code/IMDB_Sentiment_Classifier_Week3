
# NeuroNLP - Semantic Text Intelligence & Sentiment Studio

## Project Overview

NeuroNLP is a Machine Learning and Natural Language Processing project that classifies movie and product reviews as Positive or Negative.

This project was developed in three stages:
- Week 1: Baseline sentiment classification using CountVectorizer and Logistic Regression.
- Week 2: Improved sentiment classification using TF-IDF, n-grams and model evaluation.
- Week 3: An interactive Streamlit web application for single-review and batch CSV sentiment analysis.

## Dataset

- IMDB Dataset of 50K Movie Reviews
- Total reviews: 50,000
- Positive reviews: 25,000
- Negative reviews: 25,000

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Joblib

## Week 1 - Baseline Model

- Text cleaning and preprocessing
- CountVectorizer
- Logistic Regression
- Train-test split (80:20)

Baseline Test Accuracy: 87.55%

## Week 2 - Better Features and Honest Evaluation

Implemented TF-IDF vectorization with unigrams and bigrams.

Compared three models:

| Model | Accuracy |
|---|---:|
| TF-IDF + Logistic Regression | 90.07% |
| TF-IDF + Bigrams + Logistic Regression | 90.67% |
| TF-IDF + Multinomial Naive Bayes | 88.09% |

### Best Model

TF-IDF Unigrams + Bigrams + Logistic Regression

- Accuracy: 90.67%
- Precision: 89.83%
- Recall: 91.88%
- F1 Score: 90.85%

The best model improved accuracy by 3.12 percentage points compared with Week 1.

## Week 3 - Sentiment Analyzer Web App with Streamlit

Developed an interactive web application using the saved Week 2 machine learning pipeline.

### Single Review Analysis

- Enter a movie or product review.
- Predict Positive or Negative sentiment.
- Display prediction confidence.
- Show a coloured result box.
- Validate empty and short reviews.

### Batch CSV Analysis

- Upload CSV files containing multiple reviews.
- Select the review column from a dropdown.
- Predict sentiment for every valid row.
- Display positive and negative review counts.
- Show a sentiment distribution chart.
- Download prediction results as a CSV file.

### Input Validation and Error Handling

The application handles:

- Empty review input.
- Reviews containing fewer than three words.
- Empty CSV files.
- Invalid file types.
- Blank review rows.
- CSV parsing errors.

Blank review rows are excluded from prediction and reported to the user.

### Testing Results

A sample CSV containing 20 movie reviews was tested successfully.

- Total valid reviews: 20
- Positive predictions: 10
- Negative predictions: 10

Additional tests were performed for blank rows, empty files, invalid file types and short text inputs.

## Saved Machine Learning Pipeline

The best Week 2 model was saved using Joblib.

File: `sentiment_pipeline.joblib`

The pipeline is loaded using Streamlit's `st.cache_resource` to avoid reloading the model on every interaction.

## Project Structure

```text
IMDB_Sentiment_Classifier/
│
├── data/
│   └── IMDB Dataset.csv
│
├── app.py
├── sentiment_classifier.py
├── week2_sentiment.py
│
├── sentiment_pipeline.joblib
├── sentiment_model.pkl
├── vectorizer.pkl
│
├── sample_reviews.csv
├── blank_reviews.csv
│
├── week2_model_comparison.csv
├── week2_confusion_matrix.png
├── week2_top_words.png
├── week2_wrong_predictions.csv
│
├── requirements.txt
└── README.md
```

## How to Run the Project

### 1. Clone the Repository

```bash
git clone https://github.com/vasuthevananushan75-code/IMDB_Sentiment_Classifier.git

cd IMDB_Sentiment_Classifier
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

### 3. Activate Virtual Environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Streamlit Application

```bash
streamlit run app.py
```

The application will open in your browser at:

http://localhost:8501

### 6. Dataset Requirement

Download the IMDB dataset from Kaggle and place `IMDB Dataset.csv` inside the `data` folder if you want to retrain the models.

The Streamlit application requires the saved `sentiment_pipeline.joblib` file.

## Future Improvements

- Deploy the application online.
- Improve sarcasm and contextual understanding.
- Add advanced NLP models.
- Highlight important words influencing predictions.
- Develop a more advanced sentiment dashboard.

## Dataset Source

https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews

## GitHub Repository

https://github.com/vasuthevananushan75-code/IMDB_Sentiment_Classifier

## Project

NeuroNLP - Semantic Text Intelligence & Sentiment Studio

SkillMe Remote Machine Learning Internship
