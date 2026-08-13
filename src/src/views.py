import logging
import threading

import numpy as np
import pandas as pd
from django.conf import settings
from django.contrib import messages
from django.shortcuts import render
from django.views.generic import View
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

logger = logging.getLogger(__name__)

_model_lock = threading.Lock()
_model = None


def _load_model():
    """Train the classifier once and reuse it for subsequent requests."""
    global _model
    with _model_lock:
        if _model is None:
            data = pd.read_csv(settings.NEWS_DATASET_PATH)
            vectorizer = CountVectorizer()
            x = vectorizer.fit_transform(np.array(data['title']))
            y = np.array(data['label'])
            classifier = MultinomialNB()
            classifier.fit(x, y)
            _model = (vectorizer, classifier)
    return _model


class index(View):
    def get(self, request):
        return render(request, 'index.html', {'news': ''})

    def post(self, request):
        text = (request.POST.get('news') or '').strip()
        context = {'news': text}

        if not text:
            messages.error(request, 'Please enter some news text to analyse.')
            return render(request, 'index.html', context)

        if len(text) > settings.NEWS_INPUT_MAX_LENGTH:
            messages.error(
                request,
                'News text must be at most %d characters.'
                % settings.NEWS_INPUT_MAX_LENGTH,
            )
            return render(request, 'index.html', {'news': ''})

        try:
            vectorizer, classifier = _load_model()
        except Exception:
            logger.exception('Failed to load the fake news detection model')
            messages.error(request, 'The analysis service is unavailable. Try again later.')
            return render(request, 'index.html', context)

        prediction = classifier.predict(vectorizer.transform([text]))
        if prediction[0] == 'REAL':
            messages.success(request, 'News is Real')
        else:
            messages.error(request, 'News is fake')
        return render(request, 'index.html', context)
