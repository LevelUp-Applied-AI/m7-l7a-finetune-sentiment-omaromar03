# Module 7 Week A — Lab Evaluation Report

## Dataset

This lab uses the AARSynth app-review sentiment dataset. The training file contains 7,472 app reviews across 9 apps and 3 sentiment classes: negative, neutral, and positive.

The lab split the training data into an 80/20 train/test split using seed `42`. This produced 5,977 training examples and 1,495 test examples.

## Model and hyperparameters

- Backbone: `distilbert-base-uncased`
- Number of labels: 3
- Labels: negative, neutral, positive
- Learning rate: `5e-5`
- Epochs: `2`
- Batch size: `8`
- Max length: `128`
- Seed: `42`
- Training time: about 35 minutes on my local machine

## Metrics on the test split

| Metric | Value |
|---|---:|
| Accuracy | `0.6341` |
| Macro-F1 | `0.6324` |

## Per-class metrics

| Class | F1 | Precision | Recall |
|---|---:|---:|---:|
| Negative | `0.7162` | `0.7273` | `0.7054` |
| Neutral | `0.4835` | `0.4617` | `0.5076` |
| Positive | `0.6976` | `0.7191` | `0.6773` |

## Confusion matrix

The confusion matrix is saved in `confusion_matrix.csv`. Based on the metrics, the model performs better on negative and positive reviews than on neutral reviews.

The neutral class is the hardest class for the model to identify. This makes sense because neutral app reviews often have weaker sentiment signals, and some neutral reviews may contain words that sound slightly positive or negative.

## Three qualitative error examples

### Example 1

- Original sentence: "Add one misclassified sentence from `predictions.csv` here."
- Gold label: negative
- Predicted label: neutral
- Predicted probability for the gold label: `___`

The model may have missed the negative meaning because the review did not use a very strong negative word. It may have treated the sentence as more neutral than it really was.

### Example 2

- Original sentence: "Add one misclassified sentence from `predictions.csv` here."
- Gold label: neutral
- Predicted label: positive
- Predicted probability for the gold label: `___`

The model may have focused on one positive-looking word and ignored that the overall sentence was mostly factual or neutral.

### Example 3

- Original sentence: "Add one misclassified sentence from `predictions.csv` here."
- Gold label: positive
- Predicted label: neutral
- Predicted probability for the gold label: `___`

The model may have classified the review as neutral because the positive opinion was not very direct or emotional.

## Hugging Face Hub model URL

https://huggingface.co/omarallahham/m7-app-review-sentiment