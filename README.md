انسخ هذا كله كـ **نص واحد** وحطه داخل `README.md`:

````markdown
# Module 7 Week A — Lab: Fine-Tune DistilBERT for App-Review Sentiment

This project fine-tunes `distilbert-base-uncased` on a curated subset of the AARSynth app-review corpus for 3-class sentiment classification: negative, neutral, and positive. The goal of this lab is to train a sentiment classifier, evaluate it on a held-out test split, save the required evaluation artifacts, and publish the fine-tuned model to Hugging Face Hub.

## Dataset

The lab uses app-review sentiment data from the AARSynth corpus. The repository includes `data/app_reviews_train.csv` with 7,472 reviews used by the lab pipeline, `data/app_reviews_eval.csv` with 1,867 independent holdout reviews for instructor review, and `fixtures/tiny_app_reviews.csv` as a 60-row smoke-test fixture used by CI.

The training file is split internally into 80% training data and 20% test data using seed `42` for reproducibility.

## Model

The model backbone is `distilbert-base-uncased`. It is fine-tuned for sentiment classification with 3 labels: `0 = negative`, `1 = neutral`, and `2 = positive`.

The pre-trained DistilBERT model is loaded from Hugging Face, then fine-tuned on the app-review dataset.

## Hyperparameters

| Setting | Value |
|---|---:|
| Model | `distilbert-base-uncased` |
| Learning rate | `5e-5` |
| Epochs | `2` |
| Batch size | `8` |
| Max length | `128` |
| Seed | `42` |

## Results

Final test-split results from the local training run:

| Metric | Value |
|---|---:|
| Accuracy | `0.6341` |
| Macro-F1 | `0.6324` |

Per-class F1:

| Class | F1 |
|---|---:|
| Negative | `0.7162` |
| Neutral | `0.4835` |
| Positive | `0.6976` |

The model performs best on negative and positive reviews. The neutral class is the hardest to identify, which makes sense because neutral reviews often contain weaker sentiment signals or mixed wording.

## Outputs

The lab produces these committed artifacts: `metrics.json`, `predictions.csv`, `confusion_matrix.csv`, `training_log.json`, and `evaluation-report.md`.

The `model/` directory is local-only and is not committed because the fine-tuned model files are large. The model is pushed to Hugging Face Hub instead.

## Hugging Face Hub Model

The fine-tuned model was pushed to Hugging Face Hub:

https://huggingface.co/omarallahham/m7-app-review-sentiment

This model can be loaded later using:

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification

model_id = "omarallahham/m7-app-review-sentiment"

tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForSequenceClassification.from_pretrained(model_id)
```

## Quick Start

Create and activate a virtual environment, then install dependencies:

```bash
pip install -r requirements.txt
```

Log in to Hugging Face with a write-scoped token:

```bash
hf auth login
```

Run the lab pipeline:

```bash
python lab.py
```

Run tests:

```bash
pytest tests/ -v
```

## Submission

Open a Pull Request from `lab-7a-finetune-sentiment` into `main`. Then paste the PR URL into TalentLMS under Module 7 → Applied Lab 7A.

## License

This repository is provided for educational use only. See `LICENSE` for terms. You may clone and modify this repository for personal learning and practice, and reference code you wrote here in your professional portfolio. Redistribution outside this course is not permitted.
````
