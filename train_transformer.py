import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from datasets import Dataset

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    set_seed
)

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

MODEL_DIR = BASE_DIR / "models" / "transformer_model"
CHECKPOINT_DIR = BASE_DIR / "models" / "checkpoints"

# Model configuration
MODEL_NAME = "distilbert/distilroberta-base"

NUM_EPOCHS = 3
BATCH_SIZE = 8
GRADIENT_ACCUMULATION = 2
LEARNING_RATE = 2e-5
MAX_LENGTH = 128
RANDOM_STATE = 42

EMOTION_LABELS = {
    0: "sadness",
    1: "joy",
    2: "love",
    3: "anger",
    4: "fear",
    5: "surprise"
}

LABEL_TO_ID = {
    emotion: label
    for label, emotion in EMOTION_LABELS.items()
}


def get_device():

    # NVIDIA GPU
    if torch.cuda.is_available():
        return torch.device("cuda")

    # Intel GPU
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")

    # Apple Silicon GPU
    if torch.backends.mps.is_available():
        return torch.device("mps")

    # CPU fallback
    return torch.device("cpu")


def compute_metrics(eval_pred):

    logits, labels = eval_pred

    predictions = np.argmax(logits, axis=-1)

    return {
        "accuracy": accuracy_score(
            labels, predictions
        ),

        "precision": precision_score(
            labels,
            predictions,
            average="weighted",
            zero_division=0
        ),

        "recall": recall_score(
            labels,
            predictions,
            average="weighted",
            zero_division=0
        ),

        "f1_weighted": f1_score(
            labels,
            predictions,
            average="weighted",
            zero_division=0
        ),

        "f1_macro": f1_score(
            labels,
            predictions,
            average="macro",
            zero_division=0
        )
    }


def train_transformer():

    set_seed(RANDOM_STATE)

    # Detect available hardware
    device = get_device()

    logger.info(f"Available device: {device}")

    if device.type == "xpu":
        logger.info(
            f"Intel GPU: {torch.xpu.get_device_name(0)}"
        )

    elif device.type == "cuda":
        logger.info(
            f"NVIDIA GPU: {torch.cuda.get_device_name(0)}"
        )

    # Load cleaned datasets
    logger.info("Loading datasets...")

    train_df = pd.read_csv(TRAIN_PATH)
    val_df = pd.read_csv(VAL_PATH)

    logger.info(f"Training samples: {len(train_df)}")
    logger.info(f"Validation samples: {len(val_df)}")

    # Convert DataFrames into Hugging Face datasets
    train_dataset = Dataset.from_pandas(
        train_df[["text", "label"]],
        preserve_index=False
    )

    val_dataset = Dataset.from_pandas(
        val_df[["text", "label"]],
        preserve_index=False
    )

    # Load pretrained tokenizer
    logger.info("Loading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    # Tokenise text
    def tokenize(batch):

        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=MAX_LENGTH
        )

    logger.info("Tokenising datasets...")

    train_dataset = train_dataset.map(
        tokenize,
        batched=True,
        remove_columns=["text"]
    )

    val_dataset = val_dataset.map(
        tokenize,
        batched=True,
        remove_columns=["text"]
    )

    # Dynamically pad sequences within each batch
    data_collator = DataCollatorWithPadding(
        tokenizer=tokenizer
    )

    # Load pretrained DistilRoBERTa model
    logger.info("Loading pretrained model...")

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(EMOTION_LABELS),
        id2label=EMOTION_LABELS,
        label2id=LABEL_TO_ID
    )

    # Configure training
    training_args = TrainingArguments(
        output_dir=str(CHECKPOINT_DIR),

        num_train_epochs=NUM_EPOCHS,

        learning_rate=LEARNING_RATE,

        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,

        gradient_accumulation_steps=GRADIENT_ACCUMULATION,

        weight_decay=0.01,

        optim="adamw_torch",

        # Evaluate and save after each epoch
        eval_strategy="epoch",
        save_strategy="epoch",

        # Select best model using macro F1
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,

        # Logging configuration
        logging_strategy="steps",
        logging_steps=100,

        # Limit saved checkpoints
        save_total_limit=2,

        seed=RANDOM_STATE,

        # Use FP32 precision initially for stability
        fp16=False,
        bf16=False,

        # Disable pinned memory on Intel XPU
        dataloader_pin_memory=False,

        # Disable external reporting services
        report_to="none"
    )

    # Create trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics
    )

    # Verify actual training device
    logger.info(f"Trainer device: {trainer.args.device}")
    logger.info(f"Model device: {trainer.model.device}")

    if trainer.args.device.type != device.type:
        raise RuntimeError(
            f"Expected device {device}, but Trainer is "
            f"using {trainer.args.device}"
        )

    # Fine-tune model
    logger.info("Starting fine-tuning...")

    trainer.train()

    # Evaluate best model
    logger.info("Evaluating best model...")

    metrics = trainer.evaluate()

    logger.info(
        f"Accuracy: {metrics['eval_accuracy']:.4f}"
    )

    logger.info(
        f"Precision: {metrics['eval_precision']:.4f}"
    )

    logger.info(
        f"Recall: {metrics['eval_recall']:.4f}"
    )

    logger.info(
        f"Weighted F1: {metrics['eval_f1_weighted']:.4f}"
    )

    logger.info(
        f"Macro F1: {metrics['eval_f1_macro']:.4f}"
    )

    # Generate validation predictions
    results = trainer.predict(val_dataset)

    predictions = np.argmax(
        results.predictions,
        axis=-1
    )

    labels = results.label_ids

    # Generate confusion matrix
    matrix = confusion_matrix(
        labels,
        predictions,
        labels=list(EMOTION_LABELS.keys())
    )

    logger.info(
        "Emotion labels: %s",
        list(EMOTION_LABELS.values())
    )

    logger.info(f"Confusion matrix:\n{matrix}")

    # Generate classification report
    report = classification_report(
        labels,
        predictions,
        labels=list(EMOTION_LABELS.keys()),
        target_names=list(EMOTION_LABELS.values()),
        zero_division=0
    )

    logger.info(f"Classification report:\n{report}")

    # Create local model directory
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Save best model and tokenizer locally
    trainer.save_model(str(MODEL_DIR))
    tokenizer.save_pretrained(str(MODEL_DIR))

    logger.info(f"Best checkpoint: {trainer.state.best_model_checkpoint}")
    logger.info(f"Model saved to {MODEL_DIR}")
    logger.info("Transformer training complete!")


if __name__ == "__main__":
    train_transformer()
