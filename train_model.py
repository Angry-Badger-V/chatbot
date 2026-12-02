import logging
import pickle
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)

# File paths
BASE_DIR = Path(__file__).resolve().parent

TRAIN_PATH = BASE_DIR / "data" / "train.csv"
VAL_PATH = BASE_DIR / "data" / "validation.csv"

MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "emotion_model.pkl"


def train_model():

    # Load cleaned datasets
    logger.info("Loading datasets...")

    train_df = pd.read_csv(TRAIN_PATH)
    val_df = pd.read_csv(VAL_PATH)

    # Separate features and target labels
    X_train = train_df["text"]
    y_train = train_df["emotion"]

    X_val = val_df["text"]
    y_val = val_df["emotion"]

    logger.info(f"Training samples: {len(X_train)}")
    logger.info(f"Validation samples: {len(X_val)}")

    # Create classification pipeline
    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True
        )),
        ("classifier", LogisticRegression(
            max_iter=1000,
            random_state=42,
            class_weight="balanced"
        ))
    ])

    # Train the model
    logger.info("Training model...")
    model.fit(X_train, y_train)

    # Predict emotions using validation data
    logger.info("Evaluating model...")
    y_pred = model.predict(X_val)

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_val, y_pred)

    precision = precision_score(
        y_val, y_pred, average="weighted", zero_division=0
    )

    recall = recall_score(
        y_val, y_pred, average="weighted", zero_division=0
    )

    f1 = f1_score(
        y_val, y_pred, average="weighted", zero_division=0
    )

    # Log evaluation metrics
    logger.info(f"Accuracy: {accuracy:.4f}")
    logger.info(f"Precision: {precision:.4f}")
    logger.info(f"Recall: {recall:.4f}")
    logger.info(f"F1 Score: {f1:.4f}")

    # Generate and log confusion matrix
    matrix = confusion_matrix(
        y_val, y_pred, labels=model.classes_
    )

    logger.info(f"Emotion labels: {model.classes_}")
    logger.info(f"Confusion matrix:\n{matrix}")

    # Generate and log classification report
    report = classification_report(
        y_val, y_pred, zero_division=0
    )

    logger.info(f"Classification report:\n{report}")

    # Create model directory
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Save trained model locally using pickle
    with open(MODEL_PATH, "wb") as file:
        pickle.dump(model, file)

    logger.info(f"Model saved to {MODEL_PATH}")
    logger.info("Model training complete!")


if __name__ == "__main__":
    train_model()
