# AI Text Classification System

An end-to-end machine learning project for classifying English news text into 20 topics from the 20 Newsgroups dataset. The repository covers the full workflow: data loading, preprocessing, TF-IDF feature extraction, SVM training, evaluation, REST API serving, and a simple Streamlit user interface.

## Overview

This project is designed as a clean baseline for classical NLP text classification. It uses TF-IDF with unigram and bigram features, then trains a Linear Support Vector Machine with hyperparameter tuning. The final classifier is wrapped with probability calibration so the application can return top-k predictions with confidence scores.

Main capabilities:

- Train and evaluate a 20-class text classifier on 20 Newsgroups.
- Clean raw text by removing emails, URLs, non-letter characters, and extra whitespace.
- Extract sparse TF-IDF features with English stop-word filtering.
- Tune the SVM regularization parameter using cross-validation.
- Save and reload the trained model, vectorizer, and class names.
- Serve predictions through a FastAPI endpoint.
- Provide an interactive Streamlit UI for real-time prediction.

## Architecture

```text
Raw Text
   |
   v
Text Cleaning
   |
   v
TF-IDF Vectorization
   |
   v
LinearSVC + CalibratedClassifierCV
   |
   v
Top-k Labels and Confidence Scores
```

Runtime flow:

```text
Streamlit UI -> FastAPI /predict -> preprocessing -> vectorizer -> model -> JSON response
```

## Project Structure

```text
.
├── api/
│   └── app.py              # FastAPI application and prediction endpoint
├── src/
│   ├── data_loader.py      # 20 Newsgroups loading
│   ├── evaluate.py         # Accuracy, classification report, confusion matrix
│   ├── features.py         # TF-IDF feature extraction
│   ├── model.py            # SVM training, calibration, prediction helpers
│   ├── preprocess.py       # Text cleaning and preprocessing pipeline
│   └── utils.py            # Model serialization utilities
├── ui/
│   └── app.py              # Streamlit interface
├── main.py                 # Training and evaluation pipeline
├── predict.py              # Inference helper used by the API
├── requirements.txt        # Runtime dependencies
└── README.md
```

Generated artifacts:

- `models/svm_model.pkl`: trained model package.
- `outputs/confusion_matrix.png`: evaluation visualization.

These files are generated locally and are excluded from version control.

## Methodology

### Dataset

The project uses `fetch_20newsgroups` from scikit-learn. The dataset contains approximately 18,000 documents across 20 discussion categories such as computer hardware, religion, politics, sports, science, and space.

### Preprocessing

Each document is normalized before vectorization:

- Convert text to lowercase.
- Remove email addresses and URLs.
- Keep alphabetic characters only.
- Collapse repeated spaces.

This keeps the representation simple and suitable for a classical bag-of-words model.

### Feature Extraction

The model uses `TfidfVectorizer` with:

- English stop-word removal.
- Unigrams and bigrams.
- `max_df=0.7` to ignore overly common terms.
- `min_df=4` to ignore very rare terms.
- `max_features=15000` to control feature size.
- `sublinear_tf=True` to reduce the impact of very frequent terms.

### Model

The classifier is a `LinearSVC` with balanced class weights. `GridSearchCV` searches over candidate `C` values using 3-fold cross-validation. The selected SVM is then wrapped by `CalibratedClassifierCV` with isotonic calibration to support probability-like confidence scores.

### Evaluation

Running `main.py` prints:

- Accuracy.
- Precision, recall, and F1-score per class.
- Confusion matrix saved to `outputs/confusion_matrix.png`.

The current baseline is expected to reach approximately 84% accuracy on the official test split, depending on environment and library versions.

## Installation

Requirements:

- Python 3.10 or newer.
- Internet access on first run, because scikit-learn downloads the 20 Newsgroups dataset.

Create and activate a virtual environment:

```bash
python -m venv venv
source venv/Scripts/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

On Linux or macOS, activate the environment with:

```bash
source venv/bin/activate
```

## Usage

### Train and Evaluate

```bash
python main.py
```

If `models/svm_model.pkl` already exists, the script loads the saved model. Otherwise, it trains a new model and saves it locally.

### Run the API

Make sure the trained model exists first:

```bash
python main.py
```

Start FastAPI:

```bash
uvicorn api.app:app --reload
```

Open the interactive API docs:

```text
http://127.0.0.1:8000/docs
```

Example request:

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d "{\"text\":\"NASA launched a new spacecraft mission.\"}"
```

Example response:

```json
{
  "predictions": [
    {
      "label": "sci.space",
      "confidence": 0.9821,
      "confidence_percent": 98.21
    }
  ]
}
```

### Run the UI

Start the API first, then run:

```bash
streamlit run ui/app.py
```

Open:

```text
http://localhost:8501
```

## Review Notes and Improvement Ideas

The repository is conceptually solid for a Basic ML final project: it demonstrates the complete supervised learning loop and exposes the model through both API and UI layers. The code is small, readable, and aligned with the intended problem.

Recommended future improvements:

- Add automated tests for preprocessing, prediction output shape, and API responses.
- Replace broad API exception handling with proper HTTP status codes.
- Avoid reloading the dataset in the API when class names are already stored in the saved model.
- Add a configuration file or environment variables for paths, API URL, and model parameters.
- Add logging for training, inference errors, and startup failures.
- Compare the SVM baseline with Logistic Regression, Naive Bayes, and transformer-based models.
- Add Docker support for reproducible deployment.

## Technologies

- Python
- scikit-learn
- FastAPI
- Streamlit
- Matplotlib
- Seaborn

## Author

Nam Nguyen Thai Hoai
