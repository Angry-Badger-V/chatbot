from pathlib import Path
from datasets import load_dataset

DATA_DIR = Path(__file__).resolve().parent / "data"
DATASET_NAME = "dair-ai/emotion"

SPLITS = ["train", "validation", "test"]

EMOTION_LABELS = {
    0: "sadness",
    1: "joy",
    2: "love",
    3: "anger",
    4: "fear",
    5: "surprise"
}


def ingest():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if all((DATA_DIR / f"{split}.csv").exists() for split in SPLITS):
        print("Dataset already exists. Skipping download.")
        return

    print("Loading dataset from Hugging Face...")
    dataset = load_dataset(DATASET_NAME, "split")

    for split in SPLITS:
        df = dataset[split].to_pandas()
        original_count = len(df)
        df = df.dropna(subset=["text", "label"])
        df["text"] = df["text"].str.strip()
        df = df[df["text"] != ""]
        df = df[df["label"].isin(EMOTION_LABELS)]
        df = df.drop_duplicates(subset=["text", "label"])
        df["emotion"] = df["label"].map(EMOTION_LABELS)

        output_path = DATA_DIR / f"{split}.csv"
        df.to_csv(output_path, index=False)

        print(f"Saved: {output_path.name}")
        print(f"Original rows: {original_count}")
        print(f"Cleaned rows: {len(df)}")
        print(f"Removed rows: {original_count - len(df)}")

    print("Data ingestion complete!")


if __name__ == "__main__":
    ingest()
