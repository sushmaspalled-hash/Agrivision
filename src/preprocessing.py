import cv2
import numpy as np
from pathlib import Path

IMAGE_SIZE = 224

def preprocess_image(image_path):
    """
    Load and preprocess a plant leaf image.
    """

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Could not read image: {image_path}")

    # Convert BGR to RGB
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Resize image
    image = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE))

    # Normalize pixel values
    image = image.astype(np.float32) / 255.0

    return image


if __name__ == "__main__":
    dataset_path = Path("dataset/raw/color")

    image_files = list(dataset_path.rglob("*.JPG"))

    print("Total images found:", len(image_files))

    if image_files:
        processed_image = preprocess_image(image_files[0])

        print("Preprocessing successful!")
        print("Image shape:", processed_image.shape)
        print("Pixel range:", processed_image.min(), "-", processed_image.max())