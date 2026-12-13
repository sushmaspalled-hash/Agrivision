from pathlib import Path
import pandas as pd

DATASET_PATH = Path("dataset/raw/color")

SELECTED_CROPS = [
    "Tomato",
    "Potato",
    "Pepper,_bell"
]

data = []

for folder in DATASET_PATH.iterdir():
    if not folder.is_dir():
        continue

    crop_name = folder.name.split("___")[0]

    if crop_name not in SELECTED_CROPS:
        continue

    for image in folder.iterdir():
        if image.is_file() and image.suffix.lower() in [".jpg", ".jpeg", ".png"]:
            data.append({
                "image_path": str(image),
                "crop": crop_name,
                "label": folder.name
            })

df = pd.DataFrame(data)

output_path = Path("dataset/processed")
output_path.mkdir(parents=True, exist_ok=True)

df.to_csv(output_path / "selected_dataset.csv", index=False)

print("Dataset preparation completed!")
print("Total selected images:", len(df))
print("\nImages per crop:")
print(df.groupby("crop").size())
print("\nNumber of disease classes:", df["label"].nunique())
print("\nSaved to:", output_path / "selected_dataset.csv")
