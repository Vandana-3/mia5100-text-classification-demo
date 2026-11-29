"""Streamlit interface for the MIA5100 Group 8 text-classification demo."""

import random
from pathlib import Path

import pandas as pd
import streamlit as st

from model_utils import clean_statement, load_bundle, predict_statement
from test_samples import HELDOUT_TEST_SAMPLES


MODEL_PATH = Path(__file__).parent / "artifacts" / "group8_lr_tfidf.joblib"
LABELS = [
    "Anxiety",
    "Bipolar",
    "Depression",
    "Normal",
    "Personality disorder",
    "Stress",
    "Suicidal",
]
EXAMPLES = [
    "I reread the same message five times before sending it because something still felt wrong.",
    "I finished everything I needed to do and spent a quiet evening reading.",
    "I cancelled again and told them I was tired. It was easier than explaining.",
]
st.set_page_config(
    page_title="MIA5100 Human Review Demo",
    page_icon="🧭",
    layout="wide",
)


@st.cache_resource
def get_bundle():
    return load_bundle(MODEL_PATH)


if not MODEL_PATH.exists():
    st.error("The trained model artifact is unavailable.")
    st.stop()

try:
    bundle = get_bundle()
except Exception as exc:
    st.error(f"The model could not be loaded: {exc}")
    st.stop()

if "prediction" not in st.session_state:
    st.session_state.prediction = None
if "review_rows" not in st.session_state:
    st.session_state.review_rows = []

with st.sidebar:
    st.title("Group 8 Demo")
    page = st.radio(
        "Navigate",
        [
            "1 · Context and applications",
            "2 · Live model demo",
            "3 · Prediction walkthrough",
            "4 · Human review dataset",
        ],
    )
    st.divider()
    st.write("**Classifier:** Tuned Logistic Regression")
    st.write("**Features:** TF-IDF unigrams and bigrams")
    metadata = bundle.get("metadata", {})
    if metadata.get("test_accuracy") is not None:
        st.write(f"**Demo artifact holdout accuracy:** {metadata['test_accuracy']:.3f}")
    if metadata.get("test_macro_f1") is not None:
        st.write(f"**Demo artifact holdout macro F1:** {metadata['test_macro_f1']:.3f}")
    st.caption("Educational research demonstration")

st.title("Mental-Health Statement Classification")
st.caption("MIA5100 Group 8 · Course project demonstration")
st.warning(
    "Use this demo only to explore labels from the project dataset. Do not use "
    "its output for diagnosis, screening, treatment, or emergency response. "
    "Model scores do not represent clinical probabilities."
)


def show_model_output(result):
    label_col, priority_col = st.columns(2)
    label_col.metric("Predicted dataset category", result.predicted_class)
    priority_col.metric(
        "Review priority", "High" if result.needs_review else "Standard"
    )

    scores = pd.DataFrame(result.top_scores, columns=["Category", "Model score"])
    scores["Model score"] = scores["Model score"].round(3)
    st.dataframe(scores, hide_index=True, use_container_width=True)
    st.bar_chart(scores.set_index("Category"), horizontal=True)

    if result.needs_review:
        st.warning(
            "The leading scores are low or close. A reviewer should inspect this "
            "item before it is used in an analysis."
        )
    else:
        st.info(
            "The leading score is separated from the alternatives, but a person "
            "still makes the final dataset decision."
        )

    if result.influential_terms:
        with st.expander("Terms that increased the selected score"):
            st.write(
                "These words and phrases had positive Logistic Regression "
                "contributions for this label. They do not explain a person's "
                "mental health."
            )
            st.write(", ".join(term for term, _ in result.influential_terms))

    if result.predicted_class == "Suicidal":
        st.error(
            "Treat the ‘Suicidal’ output only as a dataset label. The model "
            "produces false negatives and false positives. Qualified people must "
            "assess real safety concerns."
        )


if page == "1 · Context and applications":
    st.header("Related uses of text classification")
    st.write(
        "The examples below use similar text-review workflows. They do not use or "
        "validate this course model."
    )

    crisis_col, platform_col, research_col = st.columns(3)
    with crisis_col:
        st.subheader("💬 Crisis-message queues")
        st.caption("Example: Crisis Text Line")
        st.info('“I do not know how much longer I can keep doing this.”')
        st.write(
            "Machine learning can prioritize incoming conversations by severity. "
            "A trained human counselor responds."
        )
        st.link_button(
            "Crisis Text Line technology",
            "https://www.crisistextline.org/complementary-programs/",
        )

    with platform_col:
        st.subheader("🛡️ Platform safety review")
        st.caption("Examples: Instagram and Facebook")
        st.info('“I keep disappearing from everyone and nobody notices.”')
        st.write(
            "Automated classifiers can send possible self-harm content to trained "
            "reviewers for a safety decision."
        )
        st.link_button(
            "Meta safety workflow",
            "https://about.fb.com/news/2026/07/keeping-parents-informed-teens-distress-conversations-meta-ai/",
        )

    with research_col:
        st.subheader("📄 Clinical and research text")
        st.caption("Examples: patient messages and de-identified notes")
        st.info('“The patient reports losing interest in usual activities.”')
        st.write(
            "NLP can organize large text collections or flag passages for expert "
            "review. Clinicians and researchers interpret the evidence."
        )
        st.link_button(
            "Example NLP study",
            "https://pubmed.ncbi.nlm.nih.gov/36164769/",
        )

    st.success(
        "In each example, the classifier supports a queue or research workflow. "
        "A qualified person decides what happens next."
    )


elif page == "2 · Live model demo":
    st.header("Live model demo")
    st.write(
        "Enter a fictional statement. The application applies the saved cleaning, "
        "TF-IDF vectorizer, and tuned Logistic Regression model."
    )

    if "demo_statement" not in st.session_state:
        st.session_state.demo_statement = ""
    if "demo_sample_statement" not in st.session_state:
        st.session_state.demo_sample_statement = None
    if "demo_sample_label" not in st.session_state:
        st.session_state.demo_sample_label = None

    example_col, clear_col = st.columns([2, 1])
    if example_col.button(
        "Load held-out test sample",
        use_container_width=True,
    ):
        available_examples = [
            sample
            for sample in HELDOUT_TEST_SAMPLES
            if sample["statement"] != st.session_state.demo_statement
        ]
        selected_sample = random.choice(available_examples)
        st.session_state.demo_statement = selected_sample["statement"]
        st.session_state.demo_sample_statement = selected_sample["statement"]
        st.session_state.demo_sample_label = selected_sample["label"]
        st.session_state.prediction = None
    if clear_col.button("Clear statement", use_container_width=True):
        st.session_state.demo_statement = ""
        st.session_state.demo_sample_statement = None
        st.session_state.demo_sample_label = None
        st.session_state.prediction = None

    st.caption(
        "Samples come from the project's stratified 20% test partition. The "
        "dataset labels are shown after analysis and are not clinically verified."
    )
    statement = st.text_area(
        "Statement to classify",
        height=140,
        placeholder="Enter a fictional or de-identified statement…",
        help="The application does not automatically save submitted text.",
        key="demo_statement",
    )
    if st.button("Analyse statement", type="primary", use_container_width=True):
        try:
            result = predict_statement(bundle, statement)
        except ValueError as exc:
            st.info(str(exc))
        else:
            dataset_label = (
                st.session_state.demo_sample_label
                if statement.strip() == st.session_state.demo_sample_statement
                else None
            )
            st.session_state.prediction = {
                "statement": statement.strip(),
                "result": result,
                "dataset_label": dataset_label,
            }

    if st.session_state.prediction:
        st.subheader("Model suggestion")
        current_prediction = st.session_state.prediction
        show_model_output(current_prediction["result"])
        if current_prediction.get("dataset_label"):
            dataset_label = current_prediction["dataset_label"]
            label_col, comparison_col = st.columns(2)
            label_col.metric("Held-out dataset label", dataset_label)
            label_matches = current_prediction["result"].predicted_class == dataset_label
            comparison_col.metric(
                "Prediction comparison",
                "Match" if label_matches else "Mismatch",
            )
            if not label_matches:
                st.warning(
                    "This held-out example shows a model error. The dataset label "
                    "and model prediction differ."
                )
        st.success(
            "Continue to Page 4 to confirm, correct, or defer this model suggestion."
        )

    with st.expander("How the live model works"):
        st.markdown(
            """
1. Cleaning standardizes HTML, Unicode, URLs, email addresses, and whitespace while keeping punctuation and negation.
2. The fitted TF-IDF vectorizer converts words and two-word phrases into numerical features.
3. Tuned Logistic Regression scores the seven dataset labels.
4. The interface displays alternatives and assigns a review priority.
"""
        )


elif page == "3 · Prediction walkthrough":
    st.header("What happens to one statement")
    st.write(
        "These fictional examples are passed through the saved application model so "
        "the displayed results match the actual artifact."
    )

    example_columns = st.columns(3)
    for column, example in zip(example_columns, EXAMPLES):
        example_result = predict_statement(bundle, example)
        with column:
            st.caption("Fictional example")
            st.write(f'“{example}”')
            st.metric("Model suggestion", example_result.predicted_class)
            st.write(f"**Leading score:** {example_result.top_scores[0][1]:.3f}")
            st.write(
                "**Review priority:** "
                + ("High" if example_result.needs_review else "Standard")
            )

    st.divider()
    st.subheader("One statement, step by step")
    selected_example = EXAMPLES[0]
    selected_result = predict_statement(bundle, selected_example)
    step_1, step_2, step_3, step_4 = st.columns(4)
    step_1.markdown("**1 · Input**")
    step_1.write(selected_example)
    step_2.markdown("**2 · Cleaning**")
    step_2.write(clean_statement(selected_example))
    step_3.markdown("**3 · TF-IDF + model**")
    step_3.write("20,000 unigram/bigram features\n\nTuned Logistic Regression")
    step_4.markdown("**4 · Output**")
    step_4.write(
        f"{selected_result.predicted_class}\n\n"
        f"Score {selected_result.top_scores[0][1]:.3f}\n\nHigh review priority"
    )

    st.divider()
    st.subheader("Why Logistic Regression was selected")
    comparison = pd.DataFrame(
        [
            ["Logistic Regression", 0.752, 0.701, "Selected"],
            ["Random Forest", 0.685, 0.617, "Compared"],
            ["Multinomial Naive Bayes", 0.655, 0.437, "Compared"],
        ],
        columns=["Model", "Validation accuracy", "Validation macro F1", "Role"],
    )
    st.dataframe(comparison, hide_index=True, use_container_width=True)
    st.caption(
        "These are the team's validation results. Logistic Regression had the "
        "highest macro F1 and was selected before final evaluation. The sidebar "
        "shows separate holdout results for the deployed demonstration artifact."
    )


else:
    st.header("Review and correction log")
    st.write(
        "The model proposes a label. A reviewer confirms, corrects, or defers it. "
        "Only explicitly approved fictional or de-identified text enters the "
        "session dataset."
    )

    prediction = st.session_state.prediction
    if prediction is None:
        st.info("Analyse a fictional statement on Page 2 before starting review.")
    else:
        result = prediction["result"]
        reviewed_statement = prediction["statement"]
        review_left, review_right = st.columns([1, 1])
        with review_left:
            st.subheader("Model proposal")
            st.write(f'“{reviewed_statement}”')
            st.metric("Suggested label", result.predicted_class)
            st.metric(
                "Priority", "High" if result.needs_review else "Standard"
            )
        with review_right:
            st.subheader("Reviewer decision")
            review_action = st.radio(
                "Decision",
                ["Confirm model label", "Correct label", "Needs further review"],
            )
            reviewer_label = st.selectbox(
                "Reviewer label",
                LABELS,
                index=LABELS.index(result.predicted_class),
                disabled=review_action == "Needs further review",
            )
            reviewer_note = st.text_area(
                "Reviewer note (optional)",
                placeholder="Explain the correction or ambiguity…",
            )
            approved_for_session = st.checkbox(
                "I confirm this text is fictional or de-identified and may be "
                "added to this session-only review dataset."
            )
            if st.button(
                "Add reviewed item",
                type="primary",
                use_container_width=True,
                disabled=not approved_for_session,
            ):
                final_label = (
                    "Deferred"
                    if review_action == "Needs further review"
                    else reviewer_label
                )
                st.session_state.review_rows.append(
                    {
                        "record_id": len(st.session_state.review_rows) + 1,
                        "statement": reviewed_statement,
                        "model_label": result.predicted_class,
                        "heldout_dataset_label": prediction.get("dataset_label"),
                        "reviewer_decision": review_action,
                        "reviewer_label": final_label,
                        "leading_model_score": round(result.top_scores[0][1], 4),
                        "score_margin": round(
                            result.top_scores[0][1] - result.top_scores[1][1], 4
                        ),
                        "model_flagged_for_review": result.needs_review,
                        "reviewer_note": reviewer_note.strip(),
                    }
                )
                st.success("Reviewed item added to the session dataset.")

    if st.session_state.review_rows:
        st.subheader("Session review dataset")
        review_df = pd.DataFrame(st.session_state.review_rows)
        st.dataframe(review_df, hide_index=True, use_container_width=True)
        st.download_button(
            "Download reviewed dataset as CSV",
            data=review_df.to_csv(index=False).encode("utf-8"),
            file_name="mia5100_human_review_dataset.csv",
            mime="text/csv",
            use_container_width=True,
        )
        st.caption(
            "Reviewed rows can support error analysis. Before retraining, labels "
            "would need an independent check, duplicate control, and a new "
            "train/validation/test split."
        )

    st.divider()
    st.subheader("Next model improvements")
    future_1, future_2, future_3, future_4 = st.columns(4)
    future_1.markdown("**Review key errors**")
    future_1.write("Study Depression/Suicidal mix-ups and Suicidal false negatives.")
    future_2.markdown("**Improve small classes**")
    future_2.write("Collect and verify more Stress and Personality disorder examples.")
    future_3.markdown("**Test uncertainty**")
    future_3.write("Calibrate scores, defer uncertain cases, and test another text source.")
    future_4.markdown("**Compare contextual models**")
    future_4.write("Evaluate DistilBERT or RoBERTa on the same split and metrics.")

    with st.expander("Privacy and limitations"):
        st.markdown(
            """
- Submitted text is not automatically written to a file or database.
- Review rows remain in the browser session unless downloaded.
- Hosting and network logs require a separate privacy review.
- Performance on one dataset may not generalize to new platforms or populations.
- Do not use this system for diagnosis, treatment, surveillance, or intervention.
"""
        )
