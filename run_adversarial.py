import os

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def load_model(model_path: str = "model"):
    """Load model and tokenizer from a local path. Default: 'model'."""
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model.eval()
    return model, tokenizer


def predict_one(text: str, model, tokenizer):
    inputs = tokenizer(
        str(text),
        truncation=True,
        max_length=128,
        padding=True,
        return_tensors="pt",
    )

    inputs.pop("token_type_ids", None)

    with torch.no_grad():
        outputs = model(**inputs)

    probabilities = torch.softmax(outputs.logits, dim=-1)
    predicted_index = torch.argmax(probabilities, dim=-1).item()
    predicted_probability = probabilities[0, predicted_index].item()

    label = model.config.id2label[predicted_index]

    return label, float(predicted_probability)


def normalize_label(label: str) -> str:
    label = str(label).lower()

    mapping = {
        "label_0": "negative",
        "label_1": "neutral",
        "label_2": "positive",
        "negative": "negative",
        "neutral": "neutral",
        "positive": "positive",
        "neg": "negative",
        "neu": "neutral",
        "pos": "positive",
    }

    return mapping.get(label, label)


def run_against_set(adv_csv_path: str, model, tokenizer) -> pd.DataFrame:
    """
    Run the model on every row of adv_csv_path; return a DataFrame with all
    original columns plus predicted_label, predicted_probability, correct.
    """
    df = pd.read_csv(adv_csv_path)

    predicted_labels = []
    predicted_probabilities = []
    correct_values = []

    for _, row in df.iterrows():
        predicted_label, predicted_probability = predict_one(
            row["text"],
            model,
            tokenizer,
        )

        predicted_labels.append(predicted_label)
        predicted_probabilities.append(predicted_probability)

        expected = normalize_label(row["expected_label"])
        predicted = normalize_label(predicted_label)

        correct_values.append(expected == predicted)

    df["predicted_label"] = predicted_labels
    df["predicted_probability"] = predicted_probabilities
    df["correct"] = correct_values

    return df


def main() -> None:
    """Orchestrate; write results.csv."""
    model_path = os.environ.get("MODEL_PATH", "model")
    adv_csv_path = os.environ.get("ADV_CSV_PATH", "adversarial_set.csv")
    output_path = os.environ.get("OUTPUT_PATH", "results.csv")

    model, tokenizer = load_model(model_path)
    results = run_against_set(adv_csv_path, model, tokenizer)

    results.to_csv(output_path, index=False)
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()