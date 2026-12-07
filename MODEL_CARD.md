# Model Card

## Intended use

Course demonstration of multiclass text classification and a human-review interface.

## Out of scope

Diagnosis, screening, treatment, surveillance, emergency response, automated
intervention, or decisions about an individual.

## Data and labels

The model uses seven labels supplied by the project dataset: Anxiety, Bipolar,
Depression, Normal, Personality disorder, Stress, and Suicidal. The labels were not
independently clinically verified.

## Reported performance

The team notebook selected Logistic Regression on the validation partition with
accuracy 0.75 and Macro F1 0.70 (unrounded Macro F1 0.7009). Hyperparameter tuning
reported a best five-fold cross-validation Macro F1 of 0.7071. The tuned model then
reported test accuracy 0.7603 and Macro F1 0.7099 on 10,204 untouched test statements.
Performance varied by class; the tuned classification report showed Suicidal recall
of 0.73, so safety-relevant false negatives remain.

The deployed artifact is a fallback local reproduction using the original public
CSV. Its holdout accuracy is 0.7531 and Macro F1 is 0.7034. Those artifact-provenance
values are not presented as the team's Colab evaluation results.

## Limitations

One dataset and one random holdout split cannot establish clinical validity or broad
generalization. Results may change across sources, platforms, populations, languages,
and time periods. Scores are not calibrated clinical risk estimates.
