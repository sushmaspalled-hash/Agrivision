from pathlib import Path
import pandas as pd

DATASET_PATH = Path("dataset/raw/color")

data = []

for folder in DATASET_PATH.iterdir():
    if folder.is_dir():
        image_count = sum(
            1 for img in folder.iterdir()
            if img.is_file() and img.suffix.lower() in [".jpg", ".jpeg", ".png"]
        )

        parts = folder.name.split("___")
        crop_name = parts[0]
        disease_name = parts[-1]

        data.append({
            "Crop": crop_name,
            "Disease": disease_name,
            "Class": folder.name,
            "Image_Count": image_count
        })

df = pd.DataFrame(data)

print("\nTOTAL CLASSES:", len(df))
print("TOTAL IMAGES:", df["Image_Count"].sum())

print("\nIMAGES PER CROP:")
print(df.groupby("Crop")["Image_Count"].sum())

print("\nCLASS-WISE IMAGE DISTRIBUTION:")
print(df.sort_values("Image_Count", ascending=False).to_string(index=False))

df.to_csv("dataset_analysis.csv", index=False)

print("\nAnalysis saved to dataset_analysis.csv")
