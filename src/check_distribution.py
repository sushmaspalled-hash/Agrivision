import pandas as pd

df = pd.read_csv("dataset/processed/train.csv")

print("\nTRAINING DATA DISTRIBUTION")
print("==========================")

print("\nImages per disease class:")
print(df["label"].value_counts().sort_values())

print("\nImages per crop:")
print(df["crop"].value_counts())

print("\nTotal training images:", len(df))
