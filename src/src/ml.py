"""Shared machine learning utilities for fake news detection."""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

NEWS_CSV_PATH = "D:\\workspaces\\fakeNewsDetection\\news.csv"

REAL_LABEL = 'REAL'

_classifier = None


def train_classifier(csv_path=NEWS_CSV_PATH):
    """Train the Naive Bayes classifier and return it with its vectorizer."""
    data = pd.read_csv(csv_path)
    titles = np.array(data["title"])
    labels = np.array(data["label"])

    vectorizer = CountVectorizer()
    features = vectorizer.fit_transform(titles)
    xtrain, _xtest, ytrain, _ytest = train_test_split(
        features, labels, test_size=0.2, random_state=42
    )
    model = MultinomialNB()
    model.fit(xtrain, ytrain)
    return model, vectorizer


def get_classifier(csv_path=NEWS_CSV_PATH):
    """Return the classifier, training it on first use."""
    global _classifier
    if _classifier is None:
        _classifier = train_classifier(csv_path)
    return _classifier


def predict_label(text, csv_path=NEWS_CSV_PATH):
    """Predict whether a news headline is REAL or FAKE."""
    model, vectorizer = get_classifier(csv_path)
    features = vectorizer.transform([text]).toarray()
    return model.predict(features)[0]


def is_real(text, csv_path=NEWS_CSV_PATH):
    return predict_label(text, csv_path) == REAL_LABEL
