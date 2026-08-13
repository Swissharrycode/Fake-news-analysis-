import logging

from django.conf import settings
from django.contrib import messages
from django.shortcuts import render
from django.views.generic import View

# ml lib
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = ('title', 'label')


class ModelUnavailable(Exception):
    """Raised when the classifier cannot be built from the configured dataset."""


_classifier = None


def build_classifier():
    """Train the classifier from the dataset configured in settings.NEWS_DATASET_PATH."""
    dataset_path = settings.NEWS_DATASET_PATH
    try:
        data = pd.read_csv(dataset_path)
    except FileNotFoundError as exc:
        raise ModelUnavailable(
            f'News dataset not found at "{dataset_path}". '
            'Set the NEWS_DATASET_PATH environment variable to a valid CSV file.'
        ) from exc
    except (pd.errors.ParserError, pd.errors.EmptyDataError, OSError, UnicodeDecodeError) as exc:
        raise ModelUnavailable(f'News dataset at "{dataset_path}" could not be read: {exc}') from exc

    missing = [column for column in REQUIRED_COLUMNS if column not in data.columns]
    if missing:
        raise ModelUnavailable(
            f'News dataset at "{dataset_path}" is missing required column(s): {", ".join(missing)}.'
        )

    data = data.dropna(subset=list(REQUIRED_COLUMNS))
    if data.empty:
        raise ModelUnavailable(f'News dataset at "{dataset_path}" contains no usable rows.')

    x = np.array(data['title'].astype(str))
    y = np.array(data['label'])

    cv = CountVectorizer()
    try:
        x = cv.fit_transform(x)
        xtrain, _xtest, ytrain, _ytest = train_test_split(x, y, test_size=0.2, random_state=42)
        model = MultinomialNB()
        model.fit(xtrain, ytrain)
    except ValueError as exc:
        raise ModelUnavailable(f'Could not train the classifier on "{dataset_path}": {exc}') from exc

    return cv, model


def get_classifier():
    global _classifier
    if _classifier is None:
        _classifier = build_classifier()
    return _classifier


class index(View):
    def get(self, request):
        context = {}
        context['news'] = ''
        return render(request, 'index.html', context)

    def post(self, request):
        text = (request.POST.get('news') or '').strip()
        context = {'news': text}

        if not text:
            messages.error(request, 'Please enter some news text to analyse.')
            return render(request, 'index.html', context, status=400)

        try:
            cv, model = get_classifier()
        except ModelUnavailable as exc:
            logger.exception('Classifier unavailable')
            messages.error(request, str(exc))
            return render(request, 'index.html', context, status=503)

        try:
            features = cv.transform([text]).toarray()
            prediction = model.predict(features)
        except ValueError as exc:
            logger.exception('Prediction failed for input of length %s', len(text))
            messages.error(request, f'Could not analyse this news text: {exc}')
            return render(request, 'index.html', context, status=400)

        if prediction[0] == 'REAL':
            messages.success(request, 'News is Real')
        else:
            messages.error(request, 'News is fake')
        return render(request, 'index.html', context)
