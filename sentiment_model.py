"""
sentiment_model.py
------------------
Shared utilities for the BERT Twitter Sentiment project.

This module is imported by BOTH train_bert.py and app.py so that:
  1. Tweet cleaning is identical at train time and inference time.
  2. The GUI never hardcodes a prediction - it always calls the real
     trained model through SentimentPredictor.

Author: <Your Name>
"""

import os
import re
import json

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


# --------------------------------------------------------------------------
# Text cleaning
# --------------------------------------------------------------------------
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_MENTION_RE = re.compile(r"@\w+")
_HASHTAG_SYMBOL_RE = re.compile(r"#")
_MULTISPACE_RE = re.compile(r"\s+")
_HTML_ENTITY_RE = re.compile(r"&amp;|&lt;|&gt;|&quot;|&#39;")

_HTML_ENTITY_MAP = {
    "&amp;": "&",
    "&lt;": "<",
    "&gt;": ">",
    "&quot;": '"',
    "&#39;": "'",
}


def clean_tweet(text: str) -> str:
    """
    Normalize a raw tweet for BERT tokenization.

    - Lowercases text
    - Removes URLs
    - Removes @mentions (keeps the fact something was addressed out of the
      signal, since usernames add no sentiment information)
    - Strips the '#' symbol but keeps the hashtag word (hashtag words often
      carry sentiment, e.g. #disappointed)
    - Collapses HTML entities and extra whitespace

    NOTE: Keep this function IDENTICAL between training and inference.
    Any drift here silently degrades model accuracy at inference time.
    """
    if text is None:
        return ""
    text = str(text)
    text = _HTML_ENTITY_RE.sub(lambda m: _HTML_ENTITY_MAP.get(m.group(0), ""), text)
    text = _URL_RE.sub(" ", text)
    text = _MENTION_RE.sub(" ", text)
    text = _HASHTAG_SYMBOL_RE.sub("", text)
    text = _MULTISPACE_RE.sub(" ", text).strip()
    return text


# --------------------------------------------------------------------------
# Label map persistence
# --------------------------------------------------------------------------
LABEL_MAP_FILENAME = "label_map.json"


def save_label_map(model_dir: str, id2label: dict) -> None:
    """Save {int_id: str_label} mapping alongside the saved model."""
    path = os.path.join(model_dir, LABEL_MAP_FILENAME)
    # keys must be strings in JSON
    serializable = {str(k): v for k, v in id2label.items()}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2)


def load_label_map(model_dir: str) -> dict:
    """Load {int_id: str_label} mapping from a saved model folder."""
    path = os.path.join(model_dir, LABEL_MAP_FILENAME)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Could not find {LABEL_MAP_FILENAME} in '{model_dir}'. "
            "Make sure you point Load Model at the folder produced by "
            "train_bert.py (it saves config.json, model weights, "
            "tokenizer files AND label_map.json together)."
        )
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return {int(k): v for k, v in raw.items()}


# --------------------------------------------------------------------------
# Inference wrapper
# --------------------------------------------------------------------------
class SentimentPredictor:
    """
    Loads a fine-tuned BERT sequence-classification model + tokenizer from
    a local folder (as produced by train_bert.py) and exposes a simple
    .predict(text) API used by the PyQt GUI.
    """

    def __init__(self, model_dir: str, max_length: int = 128):
        if not os.path.isdir(model_dir):
            raise NotADirectoryError(f"'{model_dir}' is not a valid folder.")

        self.model_dir = model_dir
        self.max_length = max_length
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        self.model.to(self.device)
        self.model.eval()

        self.id2label = load_label_map(model_dir)

    def predict(self, text: str) -> dict:
        """
        Predict sentiment for a single piece of text.

        Returns
        -------
        dict with keys:
            label        : str  (e.g. "Positive")
            confidence   : float (0-1, probability of the predicted class)
            probabilities: dict {label: probability} for ALL classes
            cleaned_text : str  (the text actually fed to the model)
        """
        cleaned = clean_tweet(text)
        if cleaned == "":
            raise ValueError("Input text is empty after cleaning.")

        encoded = self.tokenizer(
            cleaned,
            truncation=True,
            padding=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            logits = self.model(**encoded).logits
            probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

        pred_id = int(probs.argmax())
        probabilities = {
            self.id2label[i]: float(probs[i]) for i in range(len(probs))
        }

        return {
            "label": self.id2label[pred_id],
            "confidence": float(probs[pred_id]),
            "probabilities": probabilities,
            "cleaned_text": cleaned,
        }

    def predict_batch(self, texts) -> list:
        """Convenience helper for evaluating/predicting many texts at once."""
        return [self.predict(t) for t in texts]
