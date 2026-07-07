"""
app.py
------
PyQt6 desktop GUI for the BERT Twitter Sentiment project.

Features (per assignment spec):
  - Load Dataset button  -> loads a CSV of tweets into a table
  - Load Model button    -> loads a saved_bert_model/ folder
  - Clicking a tweet row  -> sends that tweet to the loaded BERT model
                             and displays the predicted sentiment
  - Manual text input     -> type any sentence and click Predict
  - Status bar            -> reports load/predict success or errors

Model loading and prediction run on background QThreads so the GUI never
freezes, even on CPU-only machines.

Run:
    python app.py

Author: <Your Name>
"""

import sys
import os

import pandas as pd
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QTableWidget, QTableWidgetItem, QFileDialog,
    QLineEdit, QMessageBox, QHeaderView, QFrame, QStatusBar, QSizePolicy,
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QColor

from sentiment_model import SentimentPredictor


# --------------------------------------------------------------------------
# Background workers (keep the UI responsive)
# --------------------------------------------------------------------------
class ModelLoaderThread(QThread):
    success = pyqtSignal(object)
    failure = pyqtSignal(str)

    def __init__(self, model_dir):
        super().__init__()
        self.model_dir = model_dir

    def run(self):
        try:
            predictor = SentimentPredictor(self.model_dir)
            self.success.emit(predictor)
        except Exception as e:
            self.failure.emit(str(e))


class PredictionThread(QThread):
    success = pyqtSignal(dict)
    failure = pyqtSignal(str)

    def __init__(self, predictor, text):
        super().__init__()
        self.predictor = predictor
        self.text = text

    def run(self):
        try:
            result = self.predictor.predict(self.text)
            self.success.emit(result)
        except Exception as e:
            self.failure.emit(str(e))


# --------------------------------------------------------------------------
# Styling
# --------------------------------------------------------------------------
STYLESHEET = """
QMainWindow {
    background-color: #F1F5FB;
}
QLabel#TitleLabel {
    font-size: 20px;
    font-weight: 700;
    color: #1E293B;
}
QLabel#SubtitleLabel {
    font-size: 12px;
    color: #64748B;
}
QPushButton {
    background-color: #2563EB;
    color: white;
    border: none;
    border-radius: 6px;
    padding: 8px 16px;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #1D4ED8;
}
QPushButton:disabled {
    background-color: #93C5FD;
}
QFrame#Card {
    background-color: white;
    border-radius: 10px;
    border: 1px solid #E2E8F0;
}
QLabel#SectionHeader {
    font-size: 13px;
    font-weight: 700;
    color: #334155;
}
QLabel#ModelStatus {
    font-size: 11px;
    color: #334155;
    background-color: #EFF6FF;
    border-radius: 6px;
    padding: 6px 10px;
}
QLabel#PredictionBox {
    font-size: 22px;
    font-weight: 800;
    border-radius: 8px;
    padding: 14px;
}
QTableWidget {
    background-color: white;
    border: none;
    gridline-color: #F1F5F9;
}
QHeaderView::section {
    background-color: #F8FAFC;
    padding: 6px;
    border: none;
    font-weight: 600;
    color: #475569;
}
QLineEdit {
    border: 1px solid #CBD5E1;
    border-radius: 6px;
    padding: 8px;
}
"""

SENTIMENT_COLORS = {
    "positive": ("#DCFCE7", "#15803D"),
    "negative": ("#FEE2E2", "#B91C1C"),
    "neutral": ("#FEF9C3", "#A16207"),
}


def color_for_label(label: str):
    return SENTIMENT_COLORS.get(label.strip().lower(), ("#E2E8F0", "#334155"))


# --------------------------------------------------------------------------
# Main window
# --------------------------------------------------------------------------
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Twitter Sentiment Analysis - BERT PyQt GUI")
        self.resize(1100, 650)

        self.predictor = None
        self.df = None
        self.text_col = None
        self.label_col = None

        self._build_ui()
        self.setStyleSheet(STYLESHEET)

    # ---------------------------------------------------------------- UI
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(20, 20, 20, 20)
        root.setSpacing(14)

        # Header
        header = QVBoxLayout()
        title = QLabel("Twitter Sentiment Analysis - BERT PyQt GUI")
        title.setObjectName("TitleLabel")
        subtitle = QLabel("Load dataset, load trained model, click a tweet, and view predicted sentiment.")
        subtitle.setObjectName("SubtitleLabel")
        header.addWidget(title)
        header.addWidget(subtitle)
        root.addLayout(header)

        # Toolbar row
        toolbar = QHBoxLayout()
        self.btn_load_dataset = QPushButton("Load Dataset CSV")
        self.btn_load_model = QPushButton("Load BERT Model")
        self.btn_predict_selected = QPushButton("Predict Selected")
        self.btn_load_dataset.clicked.connect(self.load_dataset)
        self.btn_load_model.clicked.connect(self.load_model)
        self.btn_predict_selected.clicked.connect(self.predict_selected_row)
        self.btn_predict_selected.setEnabled(False)

        self.model_status = QLabel("Model Status: not loaded")
        self.model_status.setObjectName("ModelStatus")

        toolbar.addWidget(self.btn_load_dataset)
        toolbar.addWidget(self.btn_load_model)
        toolbar.addWidget(self.btn_predict_selected)
        toolbar.addStretch()
        toolbar.addWidget(self.model_status)
        root.addLayout(toolbar)

        # Main content: table (left) + prediction panel (right)
        content = QHBoxLayout()
        content.setSpacing(14)

        # --- left card: dataset table
        left_card = QFrame()
        left_card.setObjectName("Card")
        left_layout = QVBoxLayout(left_card)
        left_header = QLabel("Loaded Tweets")
        left_header.setObjectName("SectionHeader")
        left_layout.addWidget(left_header)

        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["#", "Tweet Text", "Actual"])
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.table.setColumnWidth(0, 40)
        self.table.setColumnWidth(2, 90)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.cellClicked.connect(self.on_row_clicked)
        left_layout.addWidget(self.table)
        content.addWidget(left_card, stretch=3)

        # --- right card: prediction panel
        right_card = QFrame()
        right_card.setObjectName("Card")
        right_layout = QVBoxLayout(right_card)
        right_header = QLabel("Prediction Panel")
        right_header.setObjectName("SectionHeader")
        right_layout.addWidget(right_header)

        right_layout.addWidget(QLabel("Selected Sentence:"))
        self.selected_text_label = QLabel("(click a tweet, or type below)")
        self.selected_text_label.setWordWrap(True)
        right_layout.addWidget(self.selected_text_label)

        right_layout.addSpacing(10)
        self.prediction_box = QLabel("N/A")
        self.prediction_box.setObjectName("PredictionBox")
        self.prediction_box.setAlignment(Qt.AlignmentFlag.AlignCenter)
        right_layout.addWidget(self.prediction_box)

        self.confidence_label = QLabel("")
        right_layout.addWidget(self.confidence_label)
        right_layout.addStretch()

        # manual input
        right_layout.addWidget(QLabel("Type a new sentence:"))
        self.manual_input = QLineEdit()
        self.manual_input.setPlaceholderText("e.g. This update is amazing!")
        self.manual_input.returnPressed.connect(self.predict_manual_text)
        right_layout.addWidget(self.manual_input)

        self.btn_predict_manual = QPushButton("Predict")
        self.btn_predict_manual.clicked.connect(self.predict_manual_text)
        self.btn_predict_manual.setEnabled(False)
        right_layout.addWidget(self.btn_predict_manual)

        content.addWidget(right_card, stretch=2)
        root.addLayout(content)

        # Status bar
        self.status = QStatusBar()
        self.setStatusBar(self.status)
        self.status.showMessage("Ready. Load a dataset and a model to begin.")

    # ---------------------------------------------------------- dataset IO
    def load_dataset(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select Twitter Dataset CSV", "", "CSV Files (*.csv)")
        if not path:
            return
        try:
            df = pd.read_csv(path)
        except Exception as e:
            QMessageBox.critical(self, "Error Loading Dataset", str(e))
            return

        text_col = self._guess_column(df, ["text", "tweet", "Text", "Tweet", "tweet_text"])
        label_col = self._guess_column(df, ["sentiment", "label", "Sentiment", "Label"])

        if text_col is None:
            QMessageBox.critical(
                self, "Missing Column",
                "Could not find a tweet/text column. Expected one of: text, tweet, Text, Tweet."
            )
            return

        self.df = df
        self.text_col = text_col
        self.label_col = label_col

        self.table.setRowCount(0)
        for i, row in df.iterrows():
            self.table.insertRow(i)
            self.table.setItem(i, 0, QTableWidgetItem(str(i + 1)))
            self.table.setItem(i, 1, QTableWidgetItem(str(row[text_col])))
            actual = str(row[label_col]) if label_col else ""
            self.table.setItem(i, 2, QTableWidgetItem(actual))

        self.status.showMessage(
            f"Dataset loaded: {len(df)} rows from '{os.path.basename(path)}' "
            f"(text column: '{text_col}'"
            + (f", label column: '{label_col}')" if label_col else ", no label column found)")
        )

    @staticmethod
    def _guess_column(df, candidates):
        for c in candidates:
            if c in df.columns:
                return c
        return None

    # ------------------------------------------------------------ model IO
    def load_model(self):
        folder = QFileDialog.getExistingDirectory(self, "Select saved_bert_model folder")
        if not folder:
            return

        self.status.showMessage("Loading model, please wait ...")
        self.btn_load_model.setEnabled(False)

        self.loader_thread = ModelLoaderThread(folder)
        self.loader_thread.success.connect(self._on_model_loaded)
        self.loader_thread.failure.connect(self._on_model_load_failed)
        self.loader_thread.start()

    def _on_model_loaded(self, predictor):
        self.predictor = predictor
        self.model_status.setText(f"Model Status: loaded ({os.path.basename(predictor.model_dir)})")
        self.status.showMessage("Model loaded successfully. Click a tweet or type a sentence to predict.")
        self.btn_load_model.setEnabled(True)
        self.btn_predict_selected.setEnabled(True)
        self.btn_predict_manual.setEnabled(True)

    def _on_model_load_failed(self, error_msg):
        self.btn_load_model.setEnabled(True)
        self.model_status.setText("Model Status: failed to load")
        self.status.showMessage("Model failed to load. See error dialog.")
        QMessageBox.critical(self, "Error Loading Model", error_msg)

    # ------------------------------------------------------------ predict
    def on_row_clicked(self, row, _column):
        if self.df is None:
            return
        text = self.table.item(row, 1).text()
        self.selected_text_label.setText(text)
        self._run_prediction(text)

    def predict_selected_row(self):
        row = self.table.currentRow()
        if row < 0:
            QMessageBox.information(self, "No Row Selected", "Click a tweet row in the table first.")
            return
        text = self.table.item(row, 1).text()
        self.selected_text_label.setText(text)
        self._run_prediction(text)

    def predict_manual_text(self):
        text = self.manual_input.text().strip()
        if not text:
            return
        self.selected_text_label.setText(text)
        self._run_prediction(text)

    def _run_prediction(self, text):
        if self.predictor is None:
            QMessageBox.warning(self, "No Model Loaded", "Please load a trained BERT model first.")
            return

        self.status.showMessage("Predicting ...")
        self.pred_thread = PredictionThread(self.predictor, text)
        self.pred_thread.success.connect(self._on_prediction_done)
        self.pred_thread.failure.connect(self._on_prediction_failed)
        self.pred_thread.start()

    def _on_prediction_done(self, result):
        label = result["label"]
        confidence = result["confidence"]
        bg, fg = color_for_label(label)

        self.prediction_box.setText(label.upper())
        self.prediction_box.setStyleSheet(f"background-color: {bg}; color: {fg};")
        self.confidence_label.setText(f"Confidence: {confidence * 100:.1f}%")
        self.status.showMessage("Prediction complete.")

    def _on_prediction_failed(self, error_msg):
        self.status.showMessage("Prediction failed. See error dialog.")
        QMessageBox.critical(self, "Prediction Error", error_msg)


def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
