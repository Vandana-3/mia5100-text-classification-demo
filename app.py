"""Streamlit interface for the MIA5100 Group 8 text-classification application."""

import random
from pathlib import Path

import pandas as pd
import streamlit as st

from model_utils import load_bundle, predict_statement
from project_data import LIVE_QUEUE, NOTEBOOK_RESULTS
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


def highlight_priority_review(row):
    """Apply a red highlight to rows routed for priority human review."""
    if row["Route"] == "Priority human review":
        return [
            "background-color: #ffd6d6; color: #8b0000; font-weight: 700"
        ] * len(row)
    return [""] * len(row)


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
        "Imagine a community-support platform receiving hundreds of posts and chat "
        "messages every hour. Reading them in arrival order can delay attention to "
        "messages that need a faster human response. This simulation shows how the "
        "classifier can organize that incoming workload."
    )

    st.subheader("How the live scenario works")
    scenario_1, scenario_2, scenario_3, scenario_4 = st.columns(4)
    scenario_1.markdown("**1 · Message arrives**")
    scenario_1.write("A post, chat, or support message enters the platform.")
    scenario_2.markdown("**2 · Model triages**")
    scenario_2.write("The classifier assigns a category and leading score.")
    scenario_3.markdown("**3 · Queue is prioritized**")
    scenario_3.write("Uncertain or flagged messages move to priority review.")
    scenario_4.markdown("**4 · Reviewer acts**")
    scenario_4.write("A person confirms, corrects, or defers the result.")

    st.info(
        "The practical benefit is faster sorting: reviewers see the messages most "
        "likely to need attention first, while retaining control of the final decision."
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
        queue_display = (
            queue_df.assign(
                _priority=queue_df["Route"].eq("Priority human review")
            )
            .sort_values(
                by=["_priority", "Message"],
                ascending=[False, False],
                kind="stable",
            )
            .drop(columns="_priority")
        )
        styled_queue = queue_display.style.apply(
            highlight_priority_review,
            axis=1,
        )
        st.dataframe(
            styled_queue,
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
