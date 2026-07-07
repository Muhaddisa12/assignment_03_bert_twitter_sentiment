# Twitter Sentiment Analysis - BERT + PyQt Desktop App

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C)
![Transformers](https://img.shields.io/badge/Transformers-4.x-yellow)
![PyQt6](https://img.shields.io/badge/GUI-PyQt6-41CD52)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

A fine-tuned **BERT** sentiment classifier for tweets, wrapped in a native
**PyQt6 desktop application**. Load a dataset, load the trained model, click
any tweet, and see the predicted sentiment instantly, or type your own
sentence and predict it live.

> Built for the *Natural Language Processing Lab - Assignment 03* at Shifa
> Tameer-e-Millat University. This repo trains its own model on a real
> Twitter dataset (no pre-built pipelines) and ships a fully custom PyQt GUI.

---

## Demo

| Positive Prediction | Negative Prediction |
|---|---|
| ![Positive prediction in the GUI](screenshots/gui_prediction_positive.png) | ![Negative prediction in the GUI](screenshots/gui_prediction_negative.png) |

---

## Features

- **Real fine-tuned BERT model** (`bert-base-uncased`) trained end-to-end on a Twitter sentiment dataset, not a ready-made pipeline.
- **Native PyQt6 GUI**: load dataset, load model, click a tweet, predict manually, all in one window.
- **Non-blocking UI**: model loading and inference run on background `QThread`s, so the app never freezes.
- **Full evaluation suite**: accuracy, precision, recall, F1, confusion matrix, and training/validation curves.
- **Shared inference module** (`sentiment_model.py`) used by *both* the training script and the GUI, guaranteeing identical preprocessing at train and inference time, and guaranteeing the GUI never hardcodes a result.
- **One-command demo mode**: a synthetic sample dataset generator so you can sanity-check the whole pipeline in minutes.

---

## Project Structure

```
assignment_03_bert_twitter_sentiment/
├── train_bert.py               # Training + evaluation + graph generation
├── app.py                      # PyQt6 GUI application
├── sentiment_model.py          # Shared cleaning + inference logic (train & GUI both use this)
├── generate_sample_dataset.py  # Optional: quick synthetic dataset for smoke-testing
├── requirements.txt
├── README.md
├── LICENSE
├── .gitignore
├── dataset/
│   └── sample_demo.csv         # Small demo dataset (generated, not for final submission)
├── saved_bert_model/           # Created after training: config.json, weights, tokenizer, label_map.json
├── results/                    # metrics.json + all result graphs
├── screenshots/                # GUI screenshots
└── docs/
    └── report_template.md      # Short report template (Paul's critical thinking standards)
```

---

## Dataset

This project is designed to work with **any Twitter sentiment CSV** that has
a text/tweet column and a sentiment/label column. Two well-known free
options:

- **[Sentiment140](https://www.kaggle.com/datasets/kazanova/sentiment140)**: 1.6M tweets, binary positive/negative labels.
- **[Twitter and Reddit Sentiment Analysis Dataset](https://www.kaggle.com/datasets/cosmos98/twitter-and-reddit-sentimental-analysis-dataset)**: positive/negative/neutral labels.

**Column expectations:** `text` (or `tweet`) plus `sentiment` (or `label`).
`train_bert.py` accepts custom column names via `--text_col` / `--label_col`
if your CSV uses different headers.

### Quick demo dataset (optional)

To sanity-check the whole pipeline without downloading anything large:

```bash
python generate_sample_dataset.py --out dataset/sample_demo.csv --n 300
```

This creates about 300 synthetic tweets across positive/negative/neutral, just
enough to confirm training, saving, and GUI loading all work before you run
the real training job.

---

## Installation

```bash
git clone https://github.com/<your-username>/assignment_03_bert_twitter_sentiment.git
cd assignment_03_bert_twitter_sentiment

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

> A CUDA-capable GPU is strongly recommended for training (Colab/Kaggle
> both provide free GPUs). CPU training works but is slow for BERT.

---

## Usage

### 1. Train the model

```bash
python train_bert.py \
    --data_path dataset/twitter_sentiment.csv \
    --text_col text \
    --label_col sentiment \
    --model_name bert-base-uncased \
    --epochs 3 \
    --batch_size 16 \
    --output_dir saved_bert_model \
    --results_dir results
```

This will:
1. Load and clean the dataset (`sentiment_model.clean_tweet`)
2. Stratified train/test split
3. Fine-tune BERT with the Hugging Face `Trainer` API
4. Evaluate with accuracy, precision, recall, F1, confusion matrix
5. Save all result graphs to `results/`
6. Save the trained model, tokenizer, and label map to `saved_bert_model/`

### 2. Get the trained model

The trained model folder (`saved_bert_model/`) is too large for a normal git
push, so it is not committed to this repo directly. Download it from:

**`<paste your Hugging Face model repo link or GitHub Release asset link here>`**

Unzip it into the project root so you end up with a `saved_bert_model/`
folder containing `config.json`, the model weights, tokenizer files, and
`label_map.json`.

### 3. Launch the GUI

```bash
python app.py
```

Then, inside the app:
1. Click **Load BERT Model** and select the `saved_bert_model/` folder.
2. Click **Load Dataset CSV** and select your Twitter CSV.
3. Click any row in the table to see its predicted sentiment, or type a
   sentence in the manual box and click **Predict**.

---

## Results

Trained for 3 epochs on `bert-base-uncased`, batch size 16, 80/20 stratified split.

| Metric | Score |
|---|---|
| Accuracy | `0.9453` |
| Precision (weighted) | `0.9455` |
| Recall (weighted) | `0.9453` |
| F1-score (weighted) | `0.9454` |

![Training results table](results/training_results_table.png)

### Training vs Validation Loss

![Training vs validation loss curve](results/loss_curve.png)

Training loss drops steadily across all three epochs, while validation loss
bottoms out at epoch 2 and ticks back up at epoch 3 — a sign of the model
starting to overfit slightly by the final epoch, even though accuracy and F1
kept improving.

### Prediction Confidence on Sample Test Tweets

![Prediction confidence on sample test tweets](results/prediction_confidence_sample.png)

Most sample predictions land above 95% confidence; the one lower-confidence
case (tweet 2, ~77%) is a longer, more ambiguous sentence, which lines up
with where BERT-based classifiers typically struggle most.

---

## Screenshots

- `gui_prediction_positive.png`: GUI with a Positive prediction shown
- `gui_prediction_negative.png`: GUI with a Negative prediction shown

---

## Model Details

| Item | Value |
|---|---|
| Base model | `bert-base-uncased` |
| Task | Sequence classification (3 classes: -1 negative, 0 neutral, 1 positive) |
| Max sequence length | 128 tokens |
| Optimizer | AdamW (via Hugging Face Trainer defaults) |
| Train/test split | 80% / 20%, stratified |
| Framework | PyTorch + Hugging Face `transformers` |

---

## Critical Thinking Standards (Paul's Standards)

| Standard | Applied |
|---|---|
| **Clarity** | Dataset columns, label classes, and the full GUI workflow are documented above and in `docs/report_template.md`. |
| **Accuracy** | `results/metrics.json` and the results above reflect the actual evaluation run, including the mild overfitting visible in the loss curve. |
| **Precision** | Exact model checkpoint, split ratio, epoch count, and batch size are logged in `results/metrics.json` and this README. |
| **Relevance** | Every graph shown directly supports interpreting model performance (see Results). |
| **Depth** | See `docs/report_template.md` for analysis of why the model performs well/poorly on certain tweet types (sarcasm, slang, short tweets). |
| **Logic** | Training, saving, GUI loading, and prediction form one verified pipeline via the shared `sentiment_model.py` module. |
| **Fairness** | Class imbalance, slang/abbreviations, and dataset bias are discussed in `docs/report_template.md`. |

---

## Tech Stack

`Python`, `PyTorch`, `Hugging Face Transformers`, `pandas`, `scikit-learn`, `matplotlib` / `seaborn`, `PyQt6`

---

## Possible Future Improvements

- Add a confidence-threshold "uncertain" bucket for low-confidence predictions.
- Support batch prediction on an entire uploaded CSV with exported results.
- Add dark mode and a settings panel for max sequence length / model choice.
- Experiment with `distilbert-base-uncased` for a lighter, faster model.
- Address the mild overfitting seen at epoch 3 with early stopping tuned to fewer epochs, or with dropout/weight decay adjustments.

---

## License

Released under the [MIT License](LICENSE).

## Author

`Muhaddisa`, Natural Language Processing Lab, Shifa Tameer-e-Millat University.
