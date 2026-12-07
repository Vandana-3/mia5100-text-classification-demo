# MIA5100 Text Review Application

Streamlit application for Group 8's TF-IDF and Logistic Regression text classifier,
organized as a four-page review workflow.

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The fitted model bundle must exist at:

```text
artifacts/group8_lr_tfidf.joblib
```

## Scope

The app predicts one of seven labels supplied by the course-project dataset and
shows the top model scores, an uncertainty flag, and influential linear features.
Its four pages provide:

1. current text-review use cases;
2. one workspace for loading a held-out test row, running the model, comparing the
   dataset category, recording a reviewer decision, and downloading the review log;
3. a deterministic live-queue simulation that routes incoming text to human review;
4. the model pipeline, one held-out result, notebook-aligned comparison, and next steps.

The application does not automatically persist review records.

Use the application only as a course project for dataset-category prediction.
Do not use it for diagnosis, screening, treatment, or emergency response. The dataset
labels lack independent clinical verification, and results may not generalize beyond
the evaluated data.

## Model

- Conservative, meaning-preserving text cleaning
- TF-IDF with unigrams and bigrams
- Tuned Logistic Regression
- Validation comparison winner: Logistic Regression (accuracy 0.75; macro F1 0.70)
- Best 5-fold tuning CV macro F1: 0.7071
- Team notebook tuned test accuracy: 0.7603
- Team notebook tuned test macro F1: 0.7099

The displayed project results come from the saved outputs in the team Colab notebook.
The packaged artifact is a fallback local reproduction trained from the original
public Kaggle CSV. Its own holdout results remain in the artifact metadata for
provenance and are explicitly separated from the team notebook's reported results.

See [DEMO_WALKTHROUGH.md](DEMO_WALKTHROUGH.md) for the presentation script.

The dataset is not included in this repository. Source: [Sentiment Analysis for
Mental Health](https://www.kaggle.com/datasets/suchintikasarkar/sentiment-analysis-for-mental-health).
