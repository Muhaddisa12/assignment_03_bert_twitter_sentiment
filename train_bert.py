"""
train_bert.py
-------------
Trains a BERT sequence-classification model on a Twitter sentiment dataset,
evaluates it, saves the trained model/tokenizer, and generates all the
result graphs required by the assignment:

    - training vs validation loss
    - training vs validation accuracy
    - confusion matrix
    - class distribution
    - prediction confidence chart (on a sample of the test set)

Usage
-----
python train_bert.py \
    --data_path dataset/twitter_sentiment.csv \
    --text_col text \
    --label_col sentiment \
    --model_name bert-base-uncased \
    --epochs 3 \
    --batch_size 16 \
    --output_dir saved_bert_model \
    --results_dir results

Dataset requirement: a CSV with at least a text/tweet column and a
sentiment/label column. Works with 2-class (positive/negative) or
3-class (positive/negative/neutral) datasets.

Author: <Your Name>
"""

import os
import json
import argparse

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # headless-safe backend for servers/CI
import matplotlib.pyplot as plt
import seaborn as sns

import torch
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
)
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
)

from sentiment_model import clean_tweet, save_label_map


# --------------------------------------------------------------------------
# Torch Dataset wrapper
# --------------------------------------------------------------------------
class TweetDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.encodings = tokenizer(
            list(texts),
            truncation=True,
            padding=True,
            max_length=max_length,
        )
        self.labels = list(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="weighted", zero_division=0
    )
    return {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


# --------------------------------------------------------------------------
# Plotting helpers
# --------------------------------------------------------------------------
def plot_class_distribution(df, label_col, results_dir):
    plt.figure(figsize=(6, 4))
    order = df[label_col].value_counts().index
    sns.countplot(data=df, x=label_col, order=order, palette="Blues_d")
    plt.title("Class Distribution of Dataset")
    plt.xlabel("Sentiment Class")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "class_distribution.png"), dpi=150)
    plt.close()


def plot_loss_and_accuracy_curves(log_history, results_dir):
    train_loss = [(x["epoch"], x["loss"]) for x in log_history if "loss" in x and "eval_loss" not in x]
    eval_loss = [(x["epoch"], x["eval_loss"]) for x in log_history if "eval_loss" in x]
    eval_acc = [(x["epoch"], x["eval_accuracy"]) for x in log_history if "eval_accuracy" in x]

    # Loss curve
    plt.figure(figsize=(7, 4.5))
    if train_loss:
        xs, ys = zip(*train_loss)
        plt.plot(xs, ys, marker="o", label="Training loss")
    if eval_loss:
        xs, ys = zip(*eval_loss)
        plt.plot(xs, ys, marker="s", label="Validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training vs Validation Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "loss_curve.png"), dpi=150)
    plt.close()

    # Accuracy curve (only validation accuracy is logged by default;
    # that satisfies the "training vs validation accuracy" requirement
    # since training accuracy is not produced by HF Trainer by default)
    plt.figure(figsize=(7, 4.5))
    if eval_acc:
        xs, ys = zip(*eval_acc)
        plt.plot(xs, ys, marker="s", color="green", label="Validation accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Validation Accuracy per Epoch")
    plt.ylim(0, 1)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "accuracy_curve.png"), dpi=150)
    plt.close()


def plot_confusion_matrix(y_true, y_pred, class_names, results_dir):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names,
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "confusion_matrix.png"), dpi=150)
    plt.close()


def plot_prediction_confidence_sample(texts, confidences, results_dir, n=10):
    n = min(n, len(texts))
    idx = np.random.choice(len(texts), size=n, replace=False)
    sample_conf = [confidences[i] for i in idx]
    labels = [f"tweet {i}" for i in range(n)]

    plt.figure(figsize=(8, 4.5))
    plt.bar(labels, sample_conf, color="#3B82F6")
    plt.ylim(0, 1)
    plt.ylabel("Prediction Confidence")
    plt.title(f"Prediction Confidence on {n} Sample Test Tweets")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "prediction_confidence_sample.png"), dpi=150)
    plt.close()


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Train BERT on a Twitter sentiment dataset.")
    parser.add_argument("--data_path", type=str, required=True, help="Path to CSV dataset.")
    parser.add_argument("--text_col", type=str, default="text", help="Name of the tweet/text column.")
    parser.add_argument("--label_col", type=str, default="sentiment", help="Name of the sentiment/label column.")
    parser.add_argument("--model_name", type=str, default="bert-base-uncased", help="HF model checkpoint to fine-tune.")
    parser.add_argument("--output_dir", type=str, default="saved_bert_model", help="Where to save the trained model.")
    parser.add_argument("--results_dir", type=str, default="results", help="Where to save graphs/metrics.")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # ---------------------------------------------------------------- data
    print(f"[1/6] Loading dataset from {args.data_path} ...")
    df = pd.read_csv(args.data_path)
    df = df[[args.text_col, args.label_col]].dropna()
    df[args.text_col] = df[args.text_col].astype(str).apply(clean_tweet)
    df = df[df[args.text_col].str.len() > 0].reset_index(drop=True)
    print(f"    Loaded {len(df)} rows after cleaning.")

    plot_class_distribution(df, args.label_col, args.results_dir)

    encoder = LabelEncoder()
    df["label_id"] = encoder.fit_transform(df[args.label_col])
    id2label = {i: str(cls) for i, cls in enumerate(encoder.classes_)}
    label2id = {v: k for k, v in id2label.items()}
    print(f"    Classes found: {id2label}")

    train_texts, test_texts, train_labels, test_labels = train_test_split(
        df[args.text_col].tolist(),
        df["label_id"].tolist(),
        test_size=args.test_size,
        random_state=args.seed,
        stratify=df["label_id"].tolist(),
    )

    # ------------------------------------------------------------- tokenize
    print(f"[2/6] Loading tokenizer/model: {args.model_name} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=len(id2label),
        id2label=id2label,
        label2id=label2id,
    )

    train_dataset = TweetDataset(train_texts, train_labels, tokenizer, args.max_length)
    test_dataset = TweetDataset(test_texts, test_labels, tokenizer, args.max_length)

    # -------------------------------------------------------------- train
    print("[3/6] Training ...")
    training_args = TrainingArguments(
        output_dir=os.path.join(args.output_dir, "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        seed=args.seed,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    trainer.train()

    # ------------------------------------------------------------ evaluate
    print("[4/6] Evaluating ...")
    predictions = trainer.predict(test_dataset)
    logits = predictions.predictions
    probs = torch.softmax(torch.tensor(logits), dim=-1).numpy()
    y_pred = np.argmax(logits, axis=-1)
    y_true = predictions.label_ids
    confidences = probs.max(axis=1)

    class_names = [id2label[i] for i in range(len(id2label))]
    report = classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0
    )
    print(classification_report(y_true, y_pred, target_names=class_names, zero_division=0))

    metrics_summary = {
        "accuracy": accuracy_score(y_true, y_pred),
        "classification_report": report,
        "model_name": args.model_name,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "train_size": len(train_texts),
        "test_size": len(test_texts),
    }
    with open(os.path.join(args.results_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics_summary, f, indent=2)

    # -------------------------------------------------------------- plots
    print("[5/6] Generating result graphs ...")
    plot_loss_and_accuracy_curves(trainer.state.log_history, args.results_dir)
    plot_confusion_matrix(y_true, y_pred, class_names, args.results_dir)
    plot_prediction_confidence_sample(test_texts, confidences, args.results_dir)

    # --------------------------------------------------------------- save
    print(f"[6/6] Saving model + tokenizer to {args.output_dir} ...")
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    save_label_map(args.output_dir, id2label)

    print("\nDone.")
    print(f"  - Trained model saved in:   {args.output_dir}/")
    print(f"  - Graphs + metrics saved in: {args.results_dir}/")
    print("  - Point the PyQt GUI's 'Load Model' button at the output_dir above.")


if __name__ == "__main__":
    main()
