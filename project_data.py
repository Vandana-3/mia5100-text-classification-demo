"""Notebook-aligned metrics and deterministic scenarios for the demo app."""

COLAB_NOTEBOOK_URL = (
    "https://colab.research.google.com/drive/"
    "1RmBktrdveHR6Ccqab-PQ6wjZB1XWj7XN"
)

# Values copied from the saved outputs in MIA5100_GROUP_PROJECT.ipynb on
# December 6, 2026. Keep the evaluation split in each key so validation,
# cross-validation, and final-test results cannot be confused in the UI.
NOTEBOOK_RESULTS = {
    "selected_model": "Logistic Regression",
    "validation_accuracy": 0.75,
    "validation_macro_f1": 0.7009,
    "best_cv_macro_f1": 0.7071,
    "tuned_test_accuracy": 0.7603,
    "tuned_test_macro_f1": 0.7099,
    "test_rows": 10204,
    "best_c": 2.5378155082656657,
}

VALIDATION_COMPARISON = [
    {
        "Model": "Logistic Regression",
        "Accuracy": 0.75,
        "Macro F1": 0.70,
        "Outcome": "Selected",
    },
    {
        "Model": "Random Forest",
        "Accuracy": 0.68,
        "Macro F1": 0.63,
        "Outcome": "Compared",
    },
    {
        "Model": "Naive Bayes",
        "Accuracy": 0.66,
        "Macro F1": 0.52,
        "Outcome": "Compared",
    },
]

# A fixed queue makes the presentation repeatable while still demonstrating
# how one model could sit inside a continuously arriving human-review workflow.
LIVE_QUEUE = [
    {
        "source": "Community post",
        "statement": "I stayed home because I wasn't feeling well.",
    },
    {
        "source": "Support chat",
        "statement": (
            "I keep worrying about everything at night and cannot get to sleep."
        ),
    },
    {
        "source": "Forum message",
        "statement": (
            "Why is it so hard to find someone to talk to? I feel very lonely."
        ),
    },
    {
        "source": "Wellness inbox",
        "statement": (
            "I am burnt out and looking for ways to manage stress before my new job."
        ),
    },
    {
        "source": "Community post",
        "statement": (
            "I feel done and I do not know how much longer I can keep going."
        ),
    },
    {
        "source": "Support chat",
        "statement": (
            "I should message them, but I feel paralyzed and afraid to do it."
        ),
    },
]
