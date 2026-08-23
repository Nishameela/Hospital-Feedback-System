# 🏥 Hospital Feedback System

Routes free-text patient feedback into one of five department categories (Staff, Pharmacy, Facilities, Doctor, Administration) so hospital administrators can see at a glance where issues are concentrated, instead of reading every comment by hand.

```
Feedback CSV
  └─► TF-IDF Vectorization
        └─► Logistic Regression Classifier
              └─► Category Prediction (Staff / Pharmacy / Facilities / Doctor / Administration)
                    └─► Accuracy / Precision / Recall / F1 report
```

## Two classification paths

This started as an IBM Watson Studio notebook assignment that used a FLAN-T5-XXL foundation model, few-shot prompted, to do the classification. That path is preserved in `notebooks/hospital_feedback_ibm_watson.ipynb` and `src/few_shot_classifier.py` — but it needs a real IBM Cloud account, a Cloud Object Storage bucket, and a watsonx.ai project to run, and the original report itself already flagged `flan-t5-xxl` as scheduled for deprecation by IBM after July 2025.

So this repo also includes a local baseline (`src/baseline_classifier.py`): TF-IDF + Logistic Regression, no cloud account needed, runs immediately on the bundled sample dataset. `main.py` uses this by default.

**A note on what's verified:** the local baseline path has actually been run end-to-end while building this repo (see the example output below). The IBM Watson path has not — there was no IBM Cloud access available to test it, and the underlying model's availability is uncertain given the deprecation notice. Treat `few_shot_classifier.py` and the notebook as a faithful reconstruction of the original approach to run yourself, not as independently re-verified.

## Project Structure

```
Hospital-Feedback-System/
├── main.py                     # CLI entry point (baseline by default, --watson for the IBM path)
├── requirements.txt
├── data/
│   └── sample_feedback.csv      # Synthetic example feedback for demo purposes -- not real patient data
├── notebooks/
│   └── hospital_feedback_ibm_watson.ipynb   # IBM Watson few-shot path, notebook form
├── src/
│   ├── data_utils.py             # CSV loading, class distribution, stratified train/test split
│   ├── baseline_classifier.py    # TF-IDF + Logistic Regression (local, no credentials needed)
│   ├── watson_client.py          # IBM Cloud Object Storage auth (env-var based)
│   └── few_shot_classifier.py    # FLAN-T5-XXL few-shot prompting via IBM Watson ML
└── exports/                     # Generated prediction CSVs land here
```

## Getting Started

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the local baseline (no cloud account needed)

```bash
python main.py
```

```
Category distribution:
category
Facilities        10
Pharmacy          10
Doctor            10
Administration    10
Staff             10

Accuracy: 60.00%

                precision    recall  f1-score   support

Administration       0.33      0.33      0.33         3
        Doctor       0.67      0.67      0.67         3
    Facilities       0.50      0.67      0.57         3
      Pharmacy       0.67      0.67      0.67         3
         Staff       1.00      0.67      0.80         3
```

That accuracy is on a tiny 50-row synthetic demo dataset (10 examples per category, 15 held out for testing) — it's meant to prove the pipeline works end to end, not as a benchmark. Point `--csv` at a larger real dataset with `feedback_text` and `category` columns for a meaningful score.

### Run against your own data

```bash
python main.py --csv path/to/your_feedback.csv
```

### Run the original IBM Watson few-shot path

Requires `IBM_WATSON_APIKEY`, `IBM_WATSON_URL`, `IBM_WATSON_PROJECT_ID`, `IBM_COS_API_KEY`, `IBM_COS_BUCKET`, and `IBM_COS_ENDPOINT_URL` set as environment variables (never hardcoded — see `src/watson_client.py` and `src/few_shot_classifier.py`), plus `ibm-watson-machine-learning` and `ibm-cos-sdk` installed (commented out in `requirements.txt` by default since they're optional):

```bash
pip install ibm-watson-machine-learning ibm-cos-sdk
python main.py --watson
```

## Original Notebook

The IBM Watson Studio version of this pipeline — Cloud Object Storage integration, FLAN-T5-XXL few-shot prompting — is preserved in [`notebooks/hospital_feedback_ibm_watson.ipynb`](notebooks/hospital_feedback_ibm_watson.ipynb).

## Tech Stack

Python · scikit-learn · Pandas · IBM Watson Machine Learning (optional) · IBM Cloud Object Storage (optional)

## Author

**Nisha Meela** — [github.com/Nishameela](https://github.com/Nishameela)
