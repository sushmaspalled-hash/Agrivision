import pandas as pd
from sklearn.model_selection import train_test_split
from pathlib import Path

INPUT_FILE = Path("dataset/processed/selected_dataset.csv")
OUTPUT_DIR = Path("dataset/processed")

df = pd.read_csv(INPUT_FILE)

# First split: 70% training, 30% temporary
train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    random_state=42,
    stratify=df["label"]
)

# Second split: 15% validation, 15% testing
val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=42,
    stratify=temp_df["label"]
)

train_df.to_csv(OUTPUT_DIR / "train.csv", index=False)
val_df.to_csv(OUTPUT_DIR / "validation.csv", index=False)
test_df.to_csv(OUTPUT_DIR / "test.csv", index=False)

print("Dataset splitting completed!")
print("\nTraining images:", len(train_df))
print("Validation images:", len(val_df))
print("Testing images:", len(test_df))
print("\nTotal images:", len(train_df) + len(val_df) + len(test_df))
print("\nNumber of classes:", df["label"].nunique())

print("\nFiles saved in:", OUTPUT_DIR)
