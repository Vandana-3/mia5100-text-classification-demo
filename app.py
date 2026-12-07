"""Streamlit interface for the MIA5100 Group 8 text-classification application."""

import random
from pathlib import Path

import pandas as pd
import streamlit as st

from model_utils import clean_statement, load_bundle, predict_statement
from project_data import (
    COLAB_NOTEBOOK_URL,
    LIVE_QUEUE,
    NOTEBOOK_RESULTS,
    VALIDATION_COMPARISON,
)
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
PAGES = [
    "1 · Use cases",
    "2 · Classify and review",
    "3 · Live queue",
    "4 · Model and results",
]

st.set_page_config(
    page_title="MIA5100 Text Review",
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

for key, default in {
    "prediction": None,
    "review_rows": [],
    "live_queue_index": 0,
    "live_queue_rows": [],
    "statement": "",
    "sample_statement": None,
    "sample_label": None,
    "page": PAGES[0],
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

if st.session_state.page not in PAGES:
    st.session_state.page = PAGES[0]


def clear_prediction():
    st.session_state.prediction = None


def go_to_page(destination):
    st.session_state.page = destination


def show_page_navigation(previous_page=None, next_page=None):
    st.divider()
    previous_col, next_col = st.columns(2)
    if previous_page:
        previous_col.button(
            f"← {previous_page.split(' · ', 1)[1]}",
            key=f"previous_{previous_page}",
            on_click=go_to_page,
            args=(previous_page,),
            use_container_width=True,
        )
    if next_page:
        next_col.button(
            f"{next_page.split(' · ', 1)[1]} →",
            key=f"next_{next_page}",
            on_click=go_to_page,
            args=(next_page,),
            type="primary",
            use_container_width=True,
        )


def show_model_output(result):
    label_col, priority_col = st.columns(2)
    label_col.metric("Predicted category", result.predicted_class)
    priority_col.metric(
        "Review priority", "High" if result.needs_review else "Standard"
    )

    scores = pd.DataFrame(result.top_scores, columns=["Category", "Model score"])
    scores["Model score"] = scores["Model score"].round(3)
    st.bar_chart(scores.set_index("Category"), horizontal=True)

    if result.needs_review:
        st.warning("Low or closely ranked scores. Review required.")
    else:
        st.info("The leading score is separated from the alternatives.")

    if result.influential_terms:
        with st.expander("Terms affecting this score"):
            st.write(", ".join(term for term, _ in result.influential_terms))
            st.caption(
                "These are positive model contributions, not clinical explanations."
            )

    if result.predicted_class == "Suicidal":
        st.error(
            "Treat this output only as a dataset category. Qualified people must "
            "assess real safety concerns."
        )


def process_live_queue(message_count):
    """Score the next messages in the deterministic presentation queue."""
    for _ in range(message_count):
        queue_index = st.session_state.live_queue_index
        item = LIVE_QUEUE[queue_index % len(LIVE_QUEUE)]
        result = predict_statement(bundle, item["statement"])
        leading_score = result.top_scores[0][1]
        high_priority = result.needs_review or result.predicted_class == "Suicidal"
        st.session_state.live_queue_rows.append(
            {
                "Message": f"M-{queue_index + 1:03d}",
                "Arrived": f"09:{(queue_index * 2) % 60:02d}",
                "Source": item["source"],
                "Text": item["statement"],
                "Model category": result.predicted_class,
                "Leading score": round(leading_score, 3),
                "Route": "Priority human review" if high_priority else "Standard review",
            }
        )
        st.session_state.live_queue_index += 1


with st.sidebar:
    st.title("Group 8 Application")
    page = st.radio(
        "Navigate",
        PAGES,
        key="page",
    )
    st.divider()
    st.write("**Model:** Tuned Logistic Regression")
    st.write("**Features:** TF-IDF unigrams and bigrams")
    metadata = bundle.get("metadata", {})
    st.write(
        "**Colab tuned test accuracy:** "
        f"{NOTEBOOK_RESULTS['tuned_test_accuracy']:.4f}"
    )
    st.write(
        "**Colab tuned test macro F1:** "
        f"{NOTEBOOK_RESULTS['tuned_test_macro_f1']:.4f}"
    )
    st.caption("10,204-row untouched test partition")
    st.caption("MIA5100 course project")

st.title("Mental-Health Statement Classification")
st.caption("TF-IDF and tuned Logistic Regression with human review")
st.warning(
    "For course use only. Outputs are dataset categories and model scores. "
    "Do not use them for diagnosis or emergency decisions."
)


if page == "1 · Use cases":
    st.header("Where text review appears")
    st.write(
        "Text classifiers can help teams organize incoming text before a trained "
        "reviewer decides what happens next."
    )

    crisis_col, platform_col, research_col = st.columns(3)
    with crisis_col:
        st.subheader("💬 Crisis queues")
        st.caption("Crisis Text Line")
        st.info('“I do not know how much longer I can keep doing this.”')
        st.write("Prioritize incoming conversations for a human counselor.")
        st.link_button(
            "How the queue works",
            "https://www.crisistextline.org/complementary-programs/",
        )

    with platform_col:
        st.subheader("🛡️ Platform safety")
        st.caption("Instagram and Facebook")
        st.info('“I keep disappearing from everyone and nobody notices.”')
        st.write("Send flagged content to trained safety reviewers.")
        st.link_button(
            "How review works",
            "https://about.fb.com/news/2026/07/keeping-parents-informed-teens-distress-conversations-meta-ai/",
        )

    with research_col:
        st.subheader("📄 Research text")
        st.caption("Messages and de-identified notes")
        st.info('“The patient reports losing interest in usual activities.”')
        st.write("Organize large text collections for expert analysis.")
        st.link_button(
            "Research use",
            "https://pubmed.ncbi.nlm.nih.gov/36164769/",
        )

    st.divider()
    flow_1, flow_2, flow_3 = st.columns(3)
    flow_1.markdown("### 1. Incoming text")
    flow_1.write("A message or statement enters the queue.")
    flow_2.markdown("### 2. Model scoring")
    flow_2.write("The classifier assigns categories and scores.")
    flow_3.markdown("### 3. Human decision")
    flow_3.write("A reviewer confirms, corrects, or defers the result.")


elif page == "2 · Classify and review":
    st.header("Classify and review")

    step_1, step_2, step_3 = st.columns(3)
    step_1.markdown("**1 · Select text**")
    step_2.markdown("**2 · Run model**")
    step_3.markdown("**3 · Record decision**")

    load_col, clear_col = st.columns([2, 1])
    if load_col.button("Load test sample", use_container_width=True):
        available = [
            sample
            for sample in HELDOUT_TEST_SAMPLES
            if sample["statement"] != st.session_state.statement
        ]
        selected = random.choice(available)
        st.session_state.statement = selected["statement"]
        st.session_state.sample_statement = selected["statement"]
        st.session_state.sample_label = selected["label"]
        st.session_state.prediction = None

    if clear_col.button("Clear", use_container_width=True):
        st.session_state.statement = ""
        st.session_state.sample_statement = None
        st.session_state.sample_label = None
        st.session_state.prediction = None

    st.caption(
        "Test samples come from the held-out 20% partition. Dataset categories "
        "appear after scoring."
    )
    statement = st.text_area(
        "Statement",
        height=130,
        placeholder="Enter text or load a test sample",
        key="statement",
        on_change=clear_prediction,
    )

    if st.button("Run model", type="primary", use_container_width=True):
        try:
            result = predict_statement(bundle, statement)
        except ValueError as exc:
            st.info(str(exc))
        else:
            dataset_label = (
                st.session_state.sample_label
                if statement.strip() == st.session_state.sample_statement
                else None
            )
            st.session_state.prediction = {
                "statement": statement.strip(),
                "result": result,
                "dataset_label": dataset_label,
            }

    prediction = st.session_state.prediction
    if prediction is None:
        st.info("Run the model to continue to review.")
    else:
        result = prediction["result"]
        st.divider()
        st.subheader("Model output")
        show_model_output(result)

        if prediction.get("dataset_label"):
            dataset_label = prediction["dataset_label"]
            label_col, comparison_col = st.columns(2)
            label_col.metric("Dataset category", dataset_label)
            label_matches = result.predicted_class == dataset_label
            comparison_col.metric(
                "Comparison", "Match" if label_matches else "Mismatch"
            )
            if not label_matches:
                st.warning("The model prediction differs from the dataset category.")

        st.divider()
        st.subheader("Reviewer decision")
        decision = st.radio(
            "Decision",
            ["Confirm", "Correct", "Defer"],
            horizontal=True,
        )
        reviewer_label = st.selectbox(
            "Final category",
            LABELS,
            index=LABELS.index(result.predicted_class),
            disabled=decision != "Correct",
        )
        reviewer_note = st.text_area(
            "Review note",
            placeholder="Optional note",
            height=80,
        )

        if st.button("Save review", type="primary", use_container_width=True):
            final_label = {
                "Confirm": result.predicted_class,
                "Correct": reviewer_label,
                "Defer": "Deferred",
            }[decision]
            st.session_state.review_rows.append(
                {
                    "record_id": len(st.session_state.review_rows) + 1,
                    "statement": prediction["statement"],
                    "model_category": result.predicted_class,
                    "dataset_category": prediction.get("dataset_label"),
                    "review_decision": decision,
                    "final_category": final_label,
                    "leading_score": round(result.top_scores[0][1], 4),
                    "score_margin": round(
                        result.top_scores[0][1] - result.top_scores[1][1], 4
                    ),
                    "model_review_flag": result.needs_review,
                    "review_note": reviewer_note.strip(),
                }
            )
            st.success("Review saved to this session.")

        st.caption("The review log remains in this browser session until downloaded.")

    if st.session_state.review_rows:
        st.divider()
        st.subheader("Review log")
        review_df = pd.DataFrame(st.session_state.review_rows)
        st.dataframe(review_df, hide_index=True, use_container_width=True)
        st.download_button(
            "Download review log",
            data=review_df.to_csv(index=False).encode("utf-8"),
            file_name="mia5100_review_log.csv",
            mime="text/csv",
            use_container_width=True,
        )


elif page == "3 · Live queue":
    st.header("Live review queue simulation")
    st.write(
        "This tab simulates incoming messages arriving one at a time. The model "
        "scores each message and routes it to a human-review queue; it never makes "
        "an automated clinical or safety decision."
    )

    next_item = LIVE_QUEUE[st.session_state.live_queue_index % len(LIVE_QUEUE)]
    st.subheader("Next incoming message")
    source_col, message_col = st.columns([1, 3])
    source_col.metric("Source", next_item["source"])
    message_col.info(f'“{next_item["statement"]}”')

    process_col, batch_col, reset_col = st.columns([2, 2, 1])
    if process_col.button(
        "Process next message", type="primary", use_container_width=True
    ):
        process_live_queue(1)
    if batch_col.button("Process next 5", use_container_width=True):
        process_live_queue(5)
    if reset_col.button("Reset", use_container_width=True):
        st.session_state.live_queue_index = 0
        st.session_state.live_queue_rows = []

    rows = st.session_state.live_queue_rows
    st.divider()
    if not rows:
        st.info("Process a message to start the simulated live feed.")
    else:
        queue_df = pd.DataFrame(rows)
        priority_count = int(
            (queue_df["Route"] == "Priority human review").sum()
        )
        metric_1, metric_2, metric_3 = st.columns(3)
        metric_1.metric("Messages processed", len(queue_df))
        metric_2.metric("Priority reviews", priority_count)
        metric_3.metric(
            "Average leading score", f"{queue_df['Leading score'].mean():.3f}"
        )

        st.subheader("Human-review feed")
        st.dataframe(
            queue_df.iloc[::-1],
            hide_index=True,
            use_container_width=True,
            column_config={"Text": st.column_config.TextColumn(width="large")},
        )

        chart_col, latest_col = st.columns([1, 2])
        with chart_col:
            st.write("**Queue mix**")
            category_counts = (
                queue_df["Model category"].value_counts().rename("Messages")
            )
            st.bar_chart(category_counts)
        with latest_col:
            latest = rows[-1]
            st.write("**Latest routing decision**")
            st.info(
                f"{latest['Message']} → {latest['Route']}\n\n"
                f"Predicted category: **{latest['Model category']}** · "
                f"leading score: **{latest['Leading score']:.3f}**"
            )
            st.caption(
                "A production system would also need authentication, encrypted "
                "storage, audit logs, monitored latency, drift checks, and a "
                "qualified escalation policy."
            )


else:
    st.header("Model and results")

    flow_1, flow_2, flow_3, flow_4 = st.columns(4)
    flow_1.markdown("**1 · Input**")
    flow_1.write("Statement text")
    flow_2.markdown("**2 · Clean**")
    flow_2.write("HTML, Unicode, URLs, email addresses, and spacing")
    flow_3.markdown("**3 · Represent**")
    flow_3.write("Up to 20,000 TF-IDF unigram and bigram features")
    flow_4.markdown("**4 · Classify**")
    flow_4.write("Tuned Logistic Regression and seven categories")

    st.divider()
    st.subheader("Held-out result")
    selected_sample = HELDOUT_TEST_SAMPLES[0]
    selected_result = predict_statement(bundle, selected_sample["statement"])
    st.write(f'“{selected_sample["statement"]}”')
    result_1, result_2, result_3 = st.columns(3)
    result_1.metric("Dataset category", selected_sample["label"])
    result_2.metric("Model prediction", selected_result.predicted_class)
    result_3.metric("Leading score", f"{selected_result.top_scores[0][1]:.3f}")

    with st.expander("Cleaned text and influential terms"):
        st.write("**Cleaned text**")
        st.write(clean_statement(selected_sample["statement"]))
        st.write("**Terms affecting the prediction**")
        st.write(
            ", ".join(term for term, _ in selected_result.influential_terms)
            or "No positive terms returned."
        )

    st.divider()
    st.subheader("Notebook-aligned results")
    test_1, test_2, cv_metric = st.columns(3)
    test_1.metric(
        "Tuned test accuracy",
        f"{NOTEBOOK_RESULTS['tuned_test_accuracy']:.4f}",
    )
    test_2.metric(
        "Tuned test macro F1",
        f"{NOTEBOOK_RESULTS['tuned_test_macro_f1']:.4f}",
    )
    cv_metric.metric(
        "Best 5-fold CV macro F1",
        f"{NOTEBOOK_RESULTS['best_cv_macro_f1']:.4f}",
    )
    st.caption(
        "The tuned test metrics are from the untouched 10,204-row test partition. "
        "The CV score comes from tuning on the combined training and validation data."
    )

    st.subheader("Validation comparison")
    comparison = pd.DataFrame(VALIDATION_COMPARISON)
    st.dataframe(comparison, hide_index=True, use_container_width=True)
    st.caption(
        "Values are displayed at the same two-decimal precision as the Colab "
        "comparison table. Logistic Regression's unrounded validation macro F1 "
        f"is {NOTEBOOK_RESULTS['validation_macro_f1']:.4f}."
    )
    st.link_button("Open the source Colab notebook", COLAB_NOTEBOOK_URL)

    with st.expander("Why earlier numbers were different"):
        st.write(
            "Earlier app values mixed results from different evaluation stages. "
            "Validation metrics compare candidate algorithms, cross-validation "
            "selects tuning settings, and the final test metrics evaluate the tuned "
            "model once on untouched data. They should be labeled separately."
        )
        if metadata.get("test_accuracy") is not None:
            st.write(
                "The packaged demo artifact is a fallback local reproduction. Its "
                f"own holdout accuracy is {metadata['test_accuracy']:.4f} and macro "
                f"F1 is {metadata['test_macro_f1']:.4f}; these are provenance values, "
                "not the team's reported Colab results."
            )

    st.divider()
    st.subheader("Next steps")
    next_1, next_2, next_3, next_4 = st.columns(4)
    next_1.markdown("**Error review**")
    next_1.write("Study Depression and Suicidal mix-ups.")
    next_2.markdown("**Class coverage**")
    next_2.write("Verify more Stress and Personality disorder rows.")
    next_3.markdown("**Score calibration**")
    next_3.write("Set clearer thresholds for deferral.")
    next_4.markdown("**Context models**")
    next_4.write("Compare DistilBERT or RoBERTa on the same split.")

    with st.expander("Limits"):
        st.markdown(
            """
- The dataset categories lack independent clinical verification.
- One held-out split cannot establish performance on new sources or populations.
- Scores do not represent clinical risk.
- Human review remains necessary for every consequential use.
"""
        )


current_page_index = PAGES.index(page)
show_page_navigation(
    previous_page=PAGES[current_page_index - 1] if current_page_index > 0 else None,
    next_page=(
        PAGES[current_page_index + 1]
        if current_page_index < len(PAGES) - 1
        else None
    ),
)
