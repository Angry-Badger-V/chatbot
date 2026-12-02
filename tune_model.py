import logging
import pickle
from pathlib import Path

import optuna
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
MODEL_PATH = MODEL_DIR / "best_emotion_model.pkl"

N_TRIALS = 30
RANDOM_STATE = 42


def create_model(params):

    # Create classification pipeline
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, params["ngram_max"]),
            min_df=params["min_df"],
            max_df=params["max_df"],
            sublinear_tf=params["sublinear_tf"],
            max_features=params["max_features"]
        )),
        ("classifier", LogisticRegression(
            C=params["C"],
            class_weight=params["class_weight"],
            max_iter=1000,
            random_state=RANDOM_STATE
        ))
    ])


def objective(trial, X_train, y_train, X_val, y_val):

    # Define hyperparameter search space
    params = {
        "ngram_max": trial.suggest_int(
            "ngram_max", 1, 3
        ),
        "min_df": trial.suggest_int(
            "min_df", 1, 5
        ),
        "max_df": trial.suggest_float(
            "max_df", 0.8, 1.0
        ),
        "sublinear_tf": trial.suggest_categorical(
            "sublinear_tf", [True, False]
        ),
        "max_features": trial.suggest_categorical(
            "max_features", [10000, 20000, 50000, None]
        ),
        "C": trial.suggest_float(
            "C", 0.01, 100.0, log=True
        ),
        "class_weight": trial.suggest_categorical(
            "class_weight", [None, "balanced"]
        )
    }

    # Create and train model
    model = create_model(params)
    model.fit(X_train, y_train)

    # Predict validation labels
    y_pred = model.predict(X_val)

    # Calculate macro F1 score
    score = f1_score(
        y_val, y_pred,
        average="macro",
        zero_division=0
    )

    logger.info(
        f"Trial {trial.number}: Macro F1 = {score:.4f}"
    )

    return score


def tune_model():

    # Load cleaned datasets
    logger.info("Loading datasets...")

    train_df = pd.read_csv(TRAIN_PATH)
    val_df = pd.read_csv(VAL_PATH)

    X_train = train_df["text"]
    y_train = train_df["emotion"]

    X_val = val_df["text"]
    y_val = val_df["emotion"]

    # Create Optuna study
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(
            seed=RANDOM_STATE
        )
    )

    # Include the previous improved model as a trial
    study.enqueue_trial({
        "ngram_max": 2,
        "min_df": 1,
        "max_df": 1.0,
        "sublinear_tf": True,
        "max_features": None,
        "C": 1.0,
        "class_weight": "balanced"
    })

    # Run hyperparameter optimisation
    logger.info("Starting hyperparameter sweep...")

    study.optimize(
        lambda trial: objective(
            trial, X_train, y_train, X_val, y_val
        ),
        n_trials=N_TRIALS
    )

    # Log best trial results
    logger.info(f"Best trial: {study.best_trial.number}")
    logger.info(f"Best Macro F1: {study.best_value:.4f}")
    logger.info(f"Best parameters: {study.best_params}")

    # Train model using best hyperparameters
    logger.info("Training best model...")

    best_model = create_model(study.best_params)
    best_model.fit(X_train, y_train)

    # Evaluate best model
    y_pred = best_model.predict(X_val)

    accuracy = accuracy_score(y_val, y_pred)

    precision = precision_score(
        y_val, y_pred,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_val, y_pred,
        average="weighted",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_val, y_pred,
        average="weighted",
        zero_division=0
    )

    macro_f1 = f1_score(
        y_val, y_pred,
        average="macro",
        zero_division=0
    )

    # Log evaluation metrics
    logger.info(f"Accuracy: {accuracy:.4f}")
    logger.info(f"Precision: {precision:.4f}")
    logger.info(f"Recall: {recall:.4f}")
    logger.info(f"Weighted F1: {weighted_f1:.4f}")
    logger.info(f"Macro F1: {macro_f1:.4f}")

    # Log confusion matrix
    logger.info(f"Emotion labels: {best_model.classes_}")

    logger.info(
        "Confusion matrix:\n%s",
        confusion_matrix(
            y_val, y_pred,
            labels=best_model.classes_
        )
    )

    # Log classification report
    logger.info(
        "Classification report:\n%s",
        classification_report(
            y_val, y_pred, zero_division=0
        )
    )

    # Create model directory
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Save best model locally
    with open(MODEL_PATH, "wb") as file:
        pickle.dump(best_model, file)

    # Save hyperparameter trial results
    study.trials_dataframe().to_csv(
        MODEL_DIR / "optuna_trials.csv",
        index=False
    )

    logger.info(f"Best model saved to {MODEL_PATH}")
    logger.info("Hyperparameter optimisation complete!")

    optuna.visualization.plot_optimization_history(study).show()
    optuna.visualization.plot_param_importances(study).show()
    optuna.visualization.plot_parallel_coordinate(study).show()


if __name__ == "__main__":
    tune_model()
