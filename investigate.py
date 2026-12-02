import pandas as pd

df = pd.read_csv("data/train.csv")

print("Emotion distribution:")
print(df["emotion"].value_counts())

print("\nMessages containing 'i love':")

matches = df[
    df["text"].str.contains(
        r"\bi love\b",
        case=False,
        na=False
    )
]

print(matches["emotion"].value_counts())
print(matches[["text", "emotion"]].head(20))

print("\nAverage message length by emotion:")

df["word_count"] = df["text"].str.split().str.len()

print(df.groupby("emotion")["word_count"].mean())

print("\nShort messages by emotion:")

print(
    df[df["word_count"] <= 5]["emotion"].value_counts()
)
