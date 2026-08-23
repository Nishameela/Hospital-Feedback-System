"""
CLI entry point for the Hospital Feedback classification pipeline.

Runs the local TF-IDF + Logistic Regression baseline by default -- no
IBM Cloud account needed, works immediately on the bundled sample
dataset. Pass --watson to instead run the original IBM Watson FLAN-T5-XXL
few-shot path (requires IBM Cloud credentials as environment variables;
see src/few_shot_classifier.py for details, including an important
caveat about the model's deprecation status).
"""
import argparse
import sys

from src.data_utils import category_distribution, load_feedback, stratified_split
from src.baseline_classifier import BaselineFeedbackClassifier


def run_baseline(csv_path: str) -> None:
    df = load_feedback(csv_path)
    print("Category distribution:")
    print(category_distribution(df).to_string())
    print()

    X_train, X_test, y_train, y_test = stratified_split(df)
    classifier = BaselineFeedbackClassifier().fit(X_train, y_train)
    result = classifier.evaluate(X_test, y_test)

    print(f"Accuracy: {result.accuracy:.2%}")
    print()
    print(result.report)


def run_watson(csv_path: str) -> None:
    from src.few_shot_classifier import classify_batch, MissingCredentialsError

    df = load_feedback(csv_path)
    _, X_test, _, y_test = stratified_split(df)

    try:
        predictions = classify_batch(list(X_test))
    except ImportError:
        print(
            "error: ibm-watson-machine-learning isn't installed. Uncomment it in "
            "requirements.txt and `pip install -r requirements.txt`, or drop --watson "
            "to use the local baseline classifier instead.",
            file=sys.stderr,
        )
        sys.exit(1)
    except MissingCredentialsError as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)

    correct = sum(p.strip().lower() == t.strip().lower() for p, t in zip(predictions, y_test))
    print(f"IBM Watson few-shot accuracy on {len(y_test)} held-out examples: {correct / len(y_test):.2%}")
    for text, predicted, actual in zip(X_test, predictions, y_test):
        marker = "✓" if predicted.strip().lower() == actual.strip().lower() else "✗"
        print(f"  {marker} predicted={predicted!r} actual={actual!r} -- {text[:60]}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify hospital feedback into department categories.")
    parser.add_argument(
        "--csv",
        default=None,
        help="Path to a feedback CSV with feedback_text/category columns. "
        "Defaults to the bundled sample dataset.",
    )
    parser.add_argument(
        "--watson",
        action="store_true",
        help="Use the IBM Watson FLAN-T5-XXL few-shot path instead of the local baseline. "
        "Requires IBM_WATSON_APIKEY / IBM_WATSON_URL / IBM_WATSON_PROJECT_ID env vars.",
    )
    args = parser.parse_args()

    from src.data_utils import DEFAULT_CSV_PATH

    csv_path = args.csv or DEFAULT_CSV_PATH

    if args.watson:
        run_watson(csv_path)
    else:
        run_baseline(csv_path)


if __name__ == "__main__":
    main()
