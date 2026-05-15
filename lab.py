"""
Module 7 Week A — Applied Lab: Fine-Tune DistilBERT for App-Review Sentiment.

Default run: `python lab.py` reads `data/app_reviews_train.csv`.
CI smoke run: workflow sets DATA_PATH=fixtures/tiny_app_reviews.csv.

After training, push the fine-tuned model to your Hugging Face Hub account.
The model directory is local-only (gitignored).
"""

import json
import os

import numpy as np
import pandas as pd
from datasets import Dataset, DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    set_seed,
)
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
)

MODEL_NAME = "distilbert-base-uncased"
HUB_MODEL_ID = "omarallahham/m7-app-review-sentiment"

ID2LABEL = {0: "negative", 1: "neutral", 2: "positive"}
LABEL2ID = {v: k for k, v in ID2LABEL.items()}


def get_data_path() -> str:
    """
    Return DATA_PATH env var if set, otherwise return the default data path.
    Do not modify.
    """
    return os.environ.get("DATA_PATH", "data/app_reviews_train.csv")


def prepare_dataset(data_path: str, test_size: float = 0.2, seed: int = 42) -> DatasetDict:
    """
    Load CSV data and split it into train/test.
    """
    df = pd.read_csv(data_path)

    dataset = Dataset.from_pandas(df, preserve_index=False)

    split_dataset = dataset.train_test_split(
        test_size=test_size,
        seed=seed,
    )

    return split_dataset


def tokenize_dataset(ds_dict: DatasetDict, tokenizer, max_length: int = 128) -> DatasetDict:
    """
    Tokenize all splits in the DatasetDict.
    """
    def tokenize_fn(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_length,
        )

    tokenized = ds_dict.map(tokenize_fn, batched=True)

    return tokenized


def make_training_args(
    output_dir: str,
    lr: float = 5e-5,
    epochs: int = 2,
    batch_size: int = 8,
    seed: int = 42,
) -> TrainingArguments:
    """
    Return TrainingArguments configured for fine-tuning.
    """
    return TrainingArguments(
        output_dir=output_dir,
        learning_rate=lr,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        seed=seed,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=50,
        report_to="none",
        load_best_model_at_end=False,
        push_to_hub=False,
    )


def compute_metrics(eval_pred):
    """
    Compute accuracy and macro-F1.
    """
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=1)

    accuracy = accuracy_score(labels, predictions)
    macro_f1 = f1_score(labels, predictions, average="macro")

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
    }


def train_classifier(
    tokenized_ds: DatasetDict,
    model_name: str,
    training_args: TrainingArguments,
    tokenizer,
    num_labels: int = 3,
) -> Trainer:
    """
    Construct and train a Trainer.
    """
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_ds["train"],
        eval_dataset=tokenized_ds["test"],
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    trainer.train()

    return trainer


def evaluate_classifier(trainer: Trainer, tokenized_test) -> dict:
    """
    Evaluate the trained model on the test split.
    """
    prediction_output = trainer.predict(tokenized_test)

    logits = prediction_output.predictions
    labels = prediction_output.label_ids
    predictions = np.argmax(logits, axis=1)

    id2label = trainer.model.config.id2label
    label_ids = sorted([int(k) for k in id2label.keys()])
    label_names = [id2label[i] for i in label_ids]

    accuracy = accuracy_score(labels, predictions)
    macro_f1 = f1_score(labels, predictions, average="macro")

    per_class_f1_values = f1_score(
        labels,
        predictions,
        labels=label_ids,
        average=None,
        zero_division=0,
    )

    per_class_precision_values = precision_score(
        labels,
        predictions,
        labels=label_ids,
        average=None,
        zero_division=0,
    )

    per_class_recall_values = recall_score(
        labels,
        predictions,
        labels=label_ids,
        average=None,
        zero_division=0,
    )

    per_class_f1 = {
        label_names[i]: float(per_class_f1_values[i])
        for i in range(len(label_names))
    }

    per_class_precision = {
        label_names[i]: float(per_class_precision_values[i])
        for i in range(len(label_names))
    }

    per_class_recall = {
        label_names[i]: float(per_class_recall_values[i])
        for i in range(len(label_names))
    }

    return {
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "per_class_f1": per_class_f1,
        "per_class_precision": per_class_precision,
        "per_class_recall": per_class_recall,
    }


def _softmax(logits: np.ndarray) -> np.ndarray:
    """
    Numerically stable softmax over the last dimension.
    """
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)


def write_predictions_csv(
    trainer: Trainer,
    tokenized_test,
    raw_test,
    output_path: str = "predictions.csv",
) -> None:
    """
    Write predictions.csv with text, true label, predicted label,
    predicted probability, and per-class probabilities.
    """
    prediction_output = trainer.predict(tokenized_test)

    logits = prediction_output.predictions
    labels = prediction_output.label_ids

    probabilities = _softmax(logits)
    predicted_ids = np.argmax(probabilities, axis=1)

    id2label = trainer.model.config.id2label
    label_ids = sorted([int(k) for k in id2label.keys()])

    rows = []

    for i in range(len(labels)):
        predicted_id = int(predicted_ids[i])
        true_id = int(labels[i])

        row = {
            "text": raw_test["text"][i],
            "label": id2label[true_id],
            "predicted_label": id2label[predicted_id],
            "predicted_probability": float(probabilities[i][predicted_id]),
        }

        for label_id in label_ids:
            label_name = id2label[label_id]
            row[f"prob_{label_name}"] = float(probabilities[i][label_id])

        rows.append(row)

    pd.DataFrame(rows).to_csv(output_path, index=False)


def write_confusion_matrix_csv(
    trainer: Trainer,
    tokenized_test,
    output_path: str = "confusion_matrix.csv",
) -> None:
    """
    Write confusion matrix as CSV.
    Rows = true labels, columns = predicted labels.
    """
    prediction_output = trainer.predict(tokenized_test)

    logits = prediction_output.predictions
    labels = prediction_output.label_ids
    predictions = np.argmax(logits, axis=1)

    id2label = trainer.model.config.id2label
    label_ids = sorted([int(k) for k in id2label.keys()])
    label_names = [id2label[i] for i in label_ids]

    cm = confusion_matrix(
        labels,
        predictions,
        labels=label_ids,
    )

    cm_df = pd.DataFrame(
        cm,
        index=label_names,
        columns=label_names,
    )

    cm_df.to_csv(output_path)


def main() -> None:
    """
    Orchestrate the full pipeline.
    """
    set_seed(42)

    data_path = get_data_path()
    output_dir = "model"
    model_name = MODEL_NAME

    print("Loading dataset...")
    ds = prepare_dataset(data_path)

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    print("Tokenizing dataset...")
    tokenized = tokenize_dataset(ds, tokenizer)

    tokenized.set_format(
        "torch",
        columns=["input_ids", "attention_mask", "label"],
    )

    print("Creating training arguments...")
    training_args = make_training_args(output_dir)

    print("Training classifier...")
    trainer = train_classifier(
        tokenized_ds=tokenized,
        model_name=model_name,
        training_args=training_args,
        tokenizer=tokenizer,
        num_labels=3,
    )

    print("Saving model locally...")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    print("Evaluating classifier...")
    metrics = evaluate_classifier(trainer, tokenized["test"])

    print("Writing metrics.json...")
    with open("metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("Writing training_log.json...")
    with open("training_log.json", "w", encoding="utf-8") as f:
        json.dump(trainer.state.log_history, f, indent=2)

    print("Writing predictions.csv...")
    write_predictions_csv(
        trainer=trainer,
        tokenized_test=tokenized["test"],
        raw_test=ds["test"],
        output_path="predictions.csv",
    )

    print("Writing confusion_matrix.csv...")
    write_confusion_matrix_csv(
        trainer=trainer,
        tokenized_test=tokenized["test"],
        output_path="confusion_matrix.csv",
    )

    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Macro-F1: {metrics['macro_f1']:.4f}")

    print("\nPer-class F1:")
    for label_name, score in metrics["per_class_f1"].items():
        print(f"{label_name}: {score:.4f}")

    print("\nDone. Required local files were created.")

    # Push to Hugging Face Hub.
    # This will run only on your local full dataset run, not in CI.
    if os.environ.get("DATA_PATH") is None:
        try:
            print("\nPushing model to Hugging Face Hub...")
            trainer.push_to_hub(HUB_MODEL_ID)
            tokenizer.push_to_hub(HUB_MODEL_ID)
            print(f"Pushed to https://huggingface.co/{HUB_MODEL_ID}")
        except Exception as e:
            print(f"\nHF Hub push failed: {e}")
            print("Run `hf auth login` and make sure your token has Write permission.")


if __name__ == "__main__":
    main()