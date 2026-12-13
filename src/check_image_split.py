import pandas as pd

path = r"D:\Agrivision\dataset\raw\color\Tomato___Early_blight\0012b9d2-2130-4a06-a834-b1f3af34f57e___RS_Erly.B 8389.JPG"

for filename in ["train.csv", "validation.csv", "test.csv"]:
    df = pd.read_csv(f"dataset/processed/{filename}")

    match = df[df["image_path"].str.lower() == path.lower()]

    print(f"\n{filename}:")
    if len(match):
        print(match[["crop", "label", "image_path"]].to_string(index=False))
    else:
        print("Image not found in this split.")
