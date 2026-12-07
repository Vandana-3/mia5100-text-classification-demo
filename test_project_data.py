from project_data import LIVE_QUEUE, NOTEBOOK_RESULTS, VALIDATION_COMPARISON


def test_notebook_headline_metrics_match_saved_colab_outputs():
    assert NOTEBOOK_RESULTS["tuned_test_accuracy"] == 0.7603
    assert NOTEBOOK_RESULTS["tuned_test_macro_f1"] == 0.7099
    assert NOTEBOOK_RESULTS["best_cv_macro_f1"] == 0.7071
    assert NOTEBOOK_RESULTS["validation_macro_f1"] == 0.7009
    assert NOTEBOOK_RESULTS["test_rows"] == 10204


def test_validation_comparison_matches_colab_display_table():
    assert VALIDATION_COMPARISON == [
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


def test_live_queue_has_repeatable_demo_messages():
    assert len(LIVE_QUEUE) >= 5
    assert all(item["source"] and item["statement"] for item in LIVE_QUEUE)
