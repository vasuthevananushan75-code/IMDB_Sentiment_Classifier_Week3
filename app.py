
# =====================================================
# SKILLME WEEK 3
# NEURONLP - SENTIMENT ANALYZER WEB APP
# =====================================================

import streamlit as st
import pandas as pd
import joblib
import io
import re
import string

from pathlib import Path


# =====================================================
# 1. TEXT CLEANING FUNCTION
# IMPORTANT: Required to load the saved Week 2 pipeline
# =====================================================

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


# =====================================================
# 2. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="NeuroNLP - Sentiment Studio",
    page_icon="🧠",
    layout="wide"
)


# =====================================================
# 3. CUSTOM CSS
# =====================================================

st.markdown("""
<style>

.main-title {
    font-size: 40px;
    font-weight: 800;
    color: #243b64;
}

.subtitle {
    font-size: 17px;
    color: #64748b;
}

.result-positive {
    background-color: #dcfce7;
    color: #166534;
    padding: 22px;
    border-radius: 12px;
    border-left: 6px solid #16a34a;
}

.result-negative {
    background-color: #fee2e2;
    color: #991b1b;
    padding: 22px;
    border-radius: 12px;
    border-left: 6px solid #dc2626;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 4. LOAD MODEL ONLY ONCE
# =====================================================

@st.cache_resource
def load_model():

    model_path = Path("sentiment_pipeline.joblib")

    if not model_path.exists():

        raise FileNotFoundError(
            "sentiment_pipeline.joblib not found. "
            "Please check your project folder."
        )

    return joblib.load(model_path)


# =====================================================
# 5. LOAD MODEL SAFELY
# =====================================================

try:

    pipeline = load_model()

except Exception as error:

    st.error(
        f"Could not load sentiment model: {error}"
    )

    st.stop()


# =====================================================
# 6. PREDICTION FUNCTION
# =====================================================

def predict_review(review):

    prediction = int(
        pipeline.predict([review])[0]
    )

    probabilities = pipeline.predict_proba(
        [review]
    )[0]

    confidence = float(
        probabilities[prediction] * 100
    )

    sentiment = (
        "Positive"
        if prediction == 1
        else "Negative"
    )

    return sentiment, confidence


# =====================================================
# 7. APPLICATION HEADER
# =====================================================

st.markdown(
    '<div class="main-title">🧠 NeuroNLP</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Semantic Text Intelligence & Sentiment Studio'
    '</div>',
    unsafe_allow_html=True
)

st.write("")

st.info(
    "Analyze movie and product reviews using "
    "Machine Learning and Natural Language Processing."
)

st.divider()


# =====================================================
# 8. CREATE APPLICATION TABS
# =====================================================

single_tab, batch_tab = st.tabs([
    "✍️ Single Review Analysis",
    "📂 Batch CSV Analysis"
])


# =====================================================
# 9. SINGLE REVIEW ANALYSIS
# =====================================================

with single_tab:

    st.header("Single Review Analysis")

    st.write(
        "Enter a movie or product review "
        "to predict its sentiment."
    )

    review = st.text_area(
        "Enter Your Review",
        placeholder="Example: This movie was absolutely fantastic...",
        height=160
    )

    if st.button(
        "🔍 Analyze Sentiment",
        type="primary",
        use_container_width=True
    ):

        if not review.strip():

            st.warning(
                "Please enter a review before analyzing."
            )

        elif len(review.split()) < 3:

            st.warning(
                "Please enter at least 3 words."
            )

        else:

            try:

                sentiment, confidence = predict_review(
                    review.strip()
                )

                st.divider()

                st.subheader("Analysis Result")

                col1, col2 = st.columns(2)

                with col1:

                    st.metric(
                        "Predicted Sentiment",
                        sentiment
                    )

                with col2:

                    st.metric(
                        "Confidence Score",
                        f"{confidence:.2f}%"
                    )

                if sentiment == "Positive":

                    st.markdown(
                        f"""
                        <div class="result-positive">
                            <h2>😊 Positive Review</h2>
                            <p>The model predicts a positive sentiment.</p>
                            <h3>Confidence: {confidence:.2f}%</h3>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                else:

                    st.markdown(
                        f"""
                        <div class="result-negative">
                            <h2>😞 Negative Review</h2>
                            <p>The model predicts a negative sentiment.</p>
                            <h3>Confidence: {confidence:.2f}%</h3>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

            except Exception as error:

                st.error(
                    f"Prediction failed: {error}"
                )


# =====================================================
# 10. BATCH CSV ANALYSIS
# =====================================================

with batch_tab:

    st.header("Batch CSV Analysis")

    st.write(
        "Upload a CSV file containing multiple reviews."
    )

    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        help="Upload a CSV file containing review text."
    )

    if uploaded_file is not None:

        # Check file extension
        if not uploaded_file.name.lower().endswith(".csv"):

            st.error(
                "Invalid file type. Please upload a CSV file."
            )

        elif uploaded_file.size == 0:

            st.error(
                "The uploaded file is empty."
            )

        else:

            try:

                # Read uploaded CSV
                try:

                    df = pd.read_csv(
                        io.BytesIO(
                            uploaded_file.getvalue()
                        )
                    )

                except UnicodeDecodeError:

                    df = pd.read_csv(
                        io.BytesIO(
                            uploaded_file.getvalue()
                        ),
                        encoding="latin-1"
                    )

                # Check empty data
                if df.empty:

                    st.error(
                        "The CSV file contains no review records."
                    )

                elif len(df.columns) == 0:

                    st.error(
                        "No columns found in the CSV file."
                    )

                else:

                    st.success(
                        f"Successfully uploaded! "
                        f"{len(df)} rows found."
                    )

                    # Select review column
                    st.subheader("Select Review Column")

                    text_column = st.selectbox(
                        "Choose the column containing reviews:",
                        options=list(df.columns)
                    )

                    if st.button(
                        "🚀 Analyze All Reviews",
                        type="primary",
                        use_container_width=True
                    ):

                        results_df = df.copy()

                        # Convert values to text
                        review_series = (
                            results_df[text_column]
                            .fillna("")
                            .astype(str)
                        )

                        # Identify non-empty reviews
                        valid_mask = (
                            review_series.str.strip() != ""
                        )

                        valid_reviews = review_series[
                            valid_mask
                        ].tolist()

                        blank_count = int(
                            (~valid_mask).sum()
                        )

                        if blank_count > 0:

                            st.warning(
                                f"{blank_count} blank rows "
                                "were excluded from analysis."
                            )

                        if len(valid_reviews) == 0:

                            st.error(
                                "No valid reviews found in the selected column."
                            )

                        else:

                            # Make predictions
                            predictions = pipeline.predict(
                                valid_reviews
                            )

                            probabilities = pipeline.predict_proba(
                                valid_reviews
                            )

                            sentiments = []

                            confidences = []

                            for prediction, probability in zip(
                                predictions,
                                probabilities
                            ):

                                prediction = int(prediction)

                                sentiment = (
                                    "Positive"
                                    if prediction == 1
                                    else "Negative"
                                )

                                confidence = float(
                                    probability[prediction] * 100
                                )

                                sentiments.append(sentiment)

                                confidences.append(confidence)

                            # Add prediction columns
                            results_df["Predicted Sentiment"] = ""

                            results_df["Confidence"] = None

                            results_df.loc[
                                valid_mask,
                                "Predicted Sentiment"
                            ] = sentiments

                            results_df.loc[
                                valid_mask,
                                "Confidence"
                            ] = confidences

                            # Calculate summary
                            positive_count = sentiments.count(
                                "Positive"
                            )

                            negative_count = sentiments.count(
                                "Negative"
                            )

                            st.divider()

                            st.subheader("Analysis Summary")

                            col1, col2, col3 = st.columns(3)

                            with col1:

                                st.metric(
                                    "Valid Reviews",
                                    len(valid_reviews)
                                )

                            with col2:

                                st.metric(
                                    "Positive Reviews",
                                    positive_count
                                )

                            with col3:

                                st.metric(
                                    "Negative Reviews",
                                    negative_count
                                )

                            # Display results
                            st.subheader("Prediction Results")

                            st.dataframe(
                                results_df,
                                use_container_width=True
                            )

                            # Chart
                            st.subheader(
                                "Sentiment Distribution"
                            )

                            chart_data = pd.DataFrame(
                                {
                                    "Sentiment": [
                                        "Positive",
                                        "Negative"
                                    ],

                                    "Count": [
                                        positive_count,
                                        negative_count
                                    ]
                                }
                            )

                            st.bar_chart(
                                chart_data.set_index(
                                    "Sentiment"
                                )
                            )

                            # Download results
                            csv_data = results_df.to_csv(
                                index=False
                            ).encode("utf-8-sig")

                            st.download_button(
                                label="⬇️ Download Results CSV",

                                data=csv_data,

                                file_name="sentiment_analysis_results.csv",

                                mime="text/csv",

                                use_container_width=True
                            )

            except pd.errors.EmptyDataError:

                st.error(
                    "The uploaded CSV contains no readable data."
                )

            except pd.errors.ParserError:

                st.error(
                    "Invalid CSV format. Please upload a valid CSV."
                )

            except Exception as error:

                st.error(
                    f"Something went wrong: {error}"
                )


# =====================================================
# 11. FOOTER
# =====================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center;color:gray;">
        <h4>NeuroNLP - Sentiment Intelligence Studio</h4>
        Built with Python, Scikit-learn and Streamlit
        <br>
        SkillMe Machine Learning Internship
    </div>
    """,
    unsafe_allow_html=True
)
