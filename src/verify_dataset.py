from pathlib import Path
import pandas as pd

folder = Path("dataset/processed")

for filename in ["train.csv", "validation.csv", "test.csv"]:
    file_path = folder / filename

    if not file_path.exists():
        print(f"ERROR: {filename} not found!")
        continue

    df = pd.read_csv(file_path)

    print(f"\n{filename.upper()}")
    print("Total images:", len(df))
    print("Disease classes:", df["label"].nunique())
    print(df.groupby("crop").size())

print("\nDataset verification completed.")
