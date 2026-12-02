from pathlib import Path

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

# Model configuration
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "transformer_model"

CONFIDENCE_THRESHOLD = 0.60
MAX_LENGTH = 128


class EmotionClassifier:

    def __init__(self):

        # Detect available hardware
        if torch.cuda.is_available():
            self.device = "cuda"
        elif hasattr(torch, "xpu") and torch.xpu.is_available():
            self.device = "xpu"
        elif torch.backends.mps.is_available():
            self.device = "mps"
        else:
            self.device = "cpu"

        # Load saved tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL_PATH
        )

        # Load saved transformer model
        self.model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_PATH
        )

        # Move model to selected device
        self.model.to(self.device)

        # Enable evaluation mode
        self.model.eval()

        print(f"Model loaded on: {self.device}")

    def predict(self, text):

        return self.predict_with_confidence(text)["emotion"]

    def predict_with_confidence(self, text):

        # Validate input
        if not text.strip():
            raise ValueError("Text cannot be empty.")

        # Tokenise input text
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=MAX_LENGTH
        ).to(self.device)

        # Generate prediction
        with torch.inference_mode():

            outputs = self.model(**inputs)

            probabilities = torch.softmax(
                outputs.logits,
                dim=-1
            )[0].cpu()

        # Map probabilities to emotion labels
        scores = {
            self.model.config.id2label[i]: probability.item()
            for i, probability in enumerate(probabilities)
        }

        # Sort emotions by confidence
        scores = dict(
            sorted(
                scores.items(),
                key=lambda item: item[1],
                reverse=True
            )
        )

        # Find the highest scoring emotion
        predicted_emotion = max(scores, key=scores.get)
        confidence = scores[predicted_emotion]

        emotion = predicted_emotion

        # Apply confidence threshold
        if confidence < CONFIDENCE_THRESHOLD:
            emotion = "uncertain"

        return {
            "emotion": emotion,
            "predicted_emotion": predicted_emotion,
            "confidence": confidence,
            "scores": scores
        }


if __name__ == "__main__":

    classifier = EmotionClassifier()

    print("\nDistilRoBERTa Emotion Classifier")
    print("Type 'exit' to quit.")
    print(f"Confidence threshold: {CONFIDENCE_THRESHOLD:.0%}")

    while True:

        text = input("\nEnter a message: ").strip()

        if text.lower() == "exit":
            break

        if not text:
            print("Please enter a message.")
            continue

        result = classifier.predict_with_confidence(text)

        print("\n" + "-" * 40)

        print(f"Emotion: {result['emotion']}")
        print(f"Predicted emotion: {result['predicted_emotion']}")
        print(f"Confidence: {result['confidence']:.2%}")

        print("\nAll emotion probabilities:")

        for emotion, score in result["scores"].items():

            bar = "█" * int(score * 25)

            print(f"{emotion:10} {score:7.2%} | {bar}")

        print("-" * 40)
