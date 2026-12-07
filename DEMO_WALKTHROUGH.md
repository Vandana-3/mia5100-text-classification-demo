# Streamlit Presentation Walkthrough

Recommended length: **4 to 6 minutes**, with optional questions to extend the demo.

## Before presenting

1. Open the app and reset the **Live queue** tab.
2. On **Classify and review**, click **Clear** so no previous text is visible.
3. Confirm the sidebar shows tuned test accuracy **0.7603** and tuned test Macro F1
   **0.7099**.
4. Keep the Colab notebook available in another tab if the audience asks where the
   results came from.

## 1. Opening and purpose — about 40 seconds

Open **Use cases**.

> “Our project classifies mental-health-related text into seven labels supplied by
> the dataset. We use TF-IDF text features with a tuned Logistic Regression model.
> The goal of this application is not diagnosis. It demonstrates how a classifier
> could support a human-review workflow by organizing incoming text and showing
> uncertainty.”

Briefly point to the three examples.

> “The same pattern appears in support queues, platform safety review, and research:
> text arrives, a model scores it, and a qualified reviewer decides what happens.”

## 2. Single-message prediction and human review — 90 seconds

Go to **Classify and review** and click **Load test sample**, then **Run model**.

> “For a repeatable demonstration, this button loads a statement from the held-out
> test partition. When I run the model, the app applies the same conservative text
> cleaning and TF-IDF representation used by the model artifact.”

Point to the predicted category, review priority, and score chart.

> “The leading category is the model's prediction. The other bars show competing
> categories. If the top score is low or the leading categories are close, the app
> raises the review priority. These scores help us compare model alternatives; they
> are not a measure of clinical certainty.”

If a dataset category is shown:

> “Because this is a held-out row, we can compare the prediction with the dataset
> label. A mismatch is not hidden—it is surfaced for review.”

Choose **Confirm**, **Correct**, or **Defer**, and click **Save review**.

> “The reviewer can confirm the output, correct it, or defer the case. The model does
> not overwrite the human decision. The audit row records the prediction, score
> margin, review flag, and final reviewer action, and it can be downloaded as a CSV.”

## 3. Real-time situation — 90 seconds

Go to **Live queue**.

> “This tab shows how the same model could operate in a near-real-time workflow. It
> is a safe simulation—there is no live platform connection and no automatic
> intervention. Messages enter a queue, receive a model score, and are routed to a
> human.”

Click **Process next message** once.

> “One new message has arrived. The dashboard immediately shows the predicted
> category, leading score, and route. Standard cases remain in the normal review
> queue; uncertain outputs and the Suicidal dataset category receive priority human
> review.”

Click **Process next 5**.

> “Now we can see the operational view: total volume, priority-review count, average
> leading score, the latest routing decision, and the mix of predicted categories.
> Priority reviews are deliberately sorted to the top and highlighted in red, so the
> reviewer can immediately see which messages should be opened first. This is the
> part a review-team lead would monitor.”

Point to the performance values in the sidebar.

> “The saved Colab notebook reports tuned test accuracy of 0.7603 and Macro F1 of
> 0.7099 on 10,204 untouched test rows. Macro F1 is important because it gives each
> class equal weight instead of allowing the common classes to dominate the result.”

## 4. Close — about 40 seconds

> “Our result shows that a transparent linear text model can provide useful first-pass
> organization of this dataset. The application also makes its uncertainty and errors
> visible and keeps a human in the loop. The main limitations are the single dataset,
> imbalanced classes, labels without independent clinical verification, and no
> evidence yet of external validity. The next steps are class-specific error analysis,
> probability calibration, repeated validation, and comparison with contextual models
> on exactly the same splits.”

> “So the contribution is both a model and a responsible workflow demonstration—not
> a diagnostic or emergency-response product.”

## If asked about Accuracy versus Macro F1

> “Accuracy is the fraction of all predictions that are correct. Because common
> classes contribute many more rows, accuracy can look strong even if smaller classes
> perform poorly. Macro F1 calculates F1 separately for each of the seven classes and
> then gives every class equal weight. We therefore used Macro F1 as the primary model
> selection metric.”

## If asked why the live score may differ from the notebook metrics

> “The notebook metrics summarize performance over 10,204 test rows; a single message
> can be correct, incorrect, or ambiguous. Also, this repository packages a fallback
> locally reproduced artifact so the interface can run without the Colab runtime.
> The app clearly separates that artifact's provenance from the authoritative Colab
> evaluation figures.”

## Short fallback version — about 3 minutes

1. Give the opening purpose and safety boundary.
2. Run one held-out sample and save one reviewer decision.
3. Process five live-queue messages.
4. Point out the red priority rows and sidebar scores `0.7603` and `0.7099`.
5. Close with the human-in-the-loop and external-validation limitations.
