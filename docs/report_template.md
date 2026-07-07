# Assignment 03 Short Report
### Twitter Sentiment Analysis using BERT + PyQt GUI

**Name:** `<Your Name>`
**Course:** Natural Language Processing Lab
**Dataset source:** `<paste exact Kaggle/other dataset URL here>`

---

## 1. Dataset Overview

- Number of tweets: `<TODO>`
- Columns used: `text` (tweet content), `sentiment` (label)
- Classes: `<positive/negative>` or `<positive/negative/neutral>`
- Class distribution: see `results/class_distribution.png`
  - Briefly describe whether classes are balanced or imbalanced.

## 2. Model and Training Setup

- Base model: `bert-base-uncased`
- Train/test split: 80/20, stratified
- Epochs: `<TODO>`
- Batch size: `<TODO>`
- Max sequence length: 128 tokens
- Hardware used: `<CPU / GPU model>`

## 3. Results

| Metric | Score |
|---|---|
| Accuracy | `<TODO>` |
| Precision (weighted) | `<TODO>` |
| Recall (weighted) | `<TODO>` |
| F1-score (weighted) | `<TODO>` |

Insert graphs:
- `results/loss_curve.png`
- `results/accuracy_curve.png`
- `results/confusion_matrix.png`
- `results/prediction_confidence_sample.png`

## 4. GUI Workflow Summary

1. User clicks **Load BERT Model**, GUI loads `saved_bert_model/` via `SentimentPredictor`.
2. User clicks **Load Dataset CSV**, tweets populate the table.
3. Clicking a row (or typing a manual sentence) sends the cleaned text through the same tokenizer/model used in training, and the predicted label plus confidence are shown.

Insert screenshots:
- `screenshots/gui_home.png`
- `screenshots/dataset_loaded.png`
- `screenshots/model_loaded.png`
- `screenshots/prediction_result.png`

## 5. Paul's Critical Thinking Standards

**Clarity** - `<Explain dataset columns, labels, and GUI flow in your own words.>`

**Accuracy** - `<State your real metrics, including any weaknesses, e.g. "the model struggles on the neutral class.">`

**Precision** - `<Restate exact model name, split, epochs, batch size used.>`

**Relevance** - `<Explain how each graph supports your conclusions about model quality.>`

**Depth** - `<Give 2-3 concrete examples of tweets the model got wrong and hypothesize why: sarcasm, slang, negation, short length, etc.>`

**Logic** - `<Confirm the pipeline is consistent: same cleaning function at train and inference time, model loaded from the exact folder saved during training.>`

**Fairness** - `<Discuss class imbalance, possible bias in the dataset's topic/time period, and slang/abbreviation handling limitations.>`

## 6. Limitations and Future Work

- `<e.g. Model trained on English tweets only, may not generalize to other languages/dialects.>`
- `<e.g. Sarcasm and irony remain a known weakness for BERT-based sentiment classifiers.>`
- `<e.g. Larger models (RoBERTa, DeBERTa) could improve accuracy at the cost of speed.>`
