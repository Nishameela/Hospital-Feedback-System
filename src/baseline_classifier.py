"""
Local, dependency-light feedback classifier: TF-IDF + Logistic Regression.

This is a practical, runnable stand-in for the IBM Watson few-shot path in
few_shot_classifier.py -- it needs no cloud account, no API key, and no
internet access, so the project is actually demoable end-to-end without
anyone having to set up IBM Cloud infrastructure first. Same task (route
patient feedback text to a department category), same evaluation metrics
the original report used (accuracy, precision, recall, F1).
"""
from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.pipeline import Pipeline


@dataclass
class EvalResult:
    accuracy: float
    report: str


class BaselineFeedbackClassifier:
    """TF-IDF vectorization -> Logistic Regression, wrapped as a single
    fit/predict pipeline so vectorizer and model always stay in sync."""

    def __init__(self, max_features: int = 2000, ngram_range: tuple[int, int] = (1, 2)):
        self.pipeline = Pipeline(
            [
                ("tfidf", TfidfVectorizer(max_features=max_features, ngram_range=ngram_range, stop_words="english")),
                ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
            ]
        )

    def fit(self, texts, labels) -> "BaselineFeedbackClassifier":
        self.pipeline.fit(texts, labels)
        return self

    def predict(self, texts) -> list[str]:
        return list(self.pipeline.predict(texts))

    def evaluate(self, texts, true_labels) -> EvalResult:
        predictions = self.predict(texts)
        report = classification_report(true_labels, predictions, zero_division=0)
        n = len(true_labels)
        accuracy = sum(p == t for p, t in zip(predictions, true_labels)) / n if n else 0.0
        return EvalResult(accuracy=accuracy, report=report)
