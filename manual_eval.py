"""
Stretch Tuesday — Manual Evaluation Harness.

Implement these without using Trainer.predict, sklearn metrics helpers, or
Hugging Face evaluate. The goal is to make the math explicit.
"""

import numpy as np
import torch


def manual_predict(model, tokenizer, texts: list, batch_size: int = 8):
    """
    Run manual PyTorch inference over a list of texts.

    Returns (preds, probs):
      preds: shape (N,), int class indices
      probs: shape (N, num_classes), probabilities (post-softmax)
    """
    model.eval()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    all_preds = []
    all_probs = []

    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch_texts = texts[start:start + batch_size]

            encoded = tokenizer(
                batch_texts,
                truncation=True,
                max_length=128,
                padding=True,
                return_tensors="pt",
            )

            encoded = {
                key: value.to(device)
                for key, value in encoded.items()
            }

            outputs = model(**encoded)
            logits = outputs.logits

            probs = torch.softmax(logits, dim=-1)
            preds = torch.argmax(probs, dim=-1)

            all_probs.append(probs.cpu().numpy())
            all_preds.append(preds.cpu().numpy())

    preds_array = np.concatenate(all_preds, axis=0)
    probs_array = np.concatenate(all_probs, axis=0)

    return preds_array, probs_array


def compute_classification_report_from_arrays(y_true, y_pred) -> dict:
    """
    Compute accuracy, per-class precision/recall/F1, and macro-F1 from numpy
    primitives only — no sklearn, no Hugging Face evaluate.

    Returns:
      {
        "accuracy": float,
        "macro_f1": float,
        "per_class": {label_index: {"precision": ..., "recall": ..., "f1": ...}, ...},
      }
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    classes = np.unique(np.concatenate([y_true, y_pred]))

    accuracy = float(np.sum(y_true == y_pred) / len(y_true))

    per_class = {}
    f1_scores = []

    for label in classes:
        tp = np.sum((y_true == label) & (y_pred == label))
        fp = np.sum((y_true != label) & (y_pred == label))
        fn = np.sum((y_true == label) & (y_pred != label))

        if tp + fp == 0:
            precision = 0.0
        else:
            precision = tp / (tp + fp)

        if tp + fn == 0:
            recall = 0.0
        else:
            recall = tp / (tp + fn)

        if precision + recall == 0:
            f1 = 0.0
        else:
            f1 = 2 * precision * recall / (precision + recall)

        per_class[int(label)] = {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
        }

        f1_scores.append(f1)

    macro_f1 = float(np.mean(f1_scores))

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "per_class": per_class,
    }
if __name__ == "__main__":
    import json
    import pandas as pd
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    from datasets import Dataset

    MODEL_DIR = "model"
    DATA_PATH = "data/app_reviews_train.csv"

    print("Loading dataset...")
    df = pd.read_csv(DATA_PATH)

    dataset = Dataset.from_pandas(df, preserve_index=False)
    split = dataset.train_test_split(test_size=0.2, seed=42)

    test_ds = split["test"]
    texts = test_ds["text"]
    y_true = np.array(test_ds["label"])

    print("Loading model and tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)

    print("Running manual predictions...")
    preds, probs = manual_predict(model, tokenizer, texts, batch_size=8)

    print("Computing manual metrics...")
    report = compute_classification_report_from_arrays(y_true, preds)

    np.save("manual_preds.npy", preds)
    np.save("manual_probs.npy", probs)
    np.save("manual_y_true.npy", y_true)

    with open("manual_metrics.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("Manual evaluation complete.")
    print(f"Accuracy: {report['accuracy']:.4f}")
    print(f"Macro-F1: {report['macro_f1']:.4f}")

    print("\nPer-class metrics:")
    for label_id, metrics in report["per_class"].items():
        print(
            f"Class {label_id}: "
            f"P={metrics['precision']:.4f}, "
            f"R={metrics['recall']:.4f}, "
            f"F1={metrics['f1']:.4f}"
        )