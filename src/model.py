import pandas as pd
import tensorflow as tf
from pathlib import Path
from tensorflow.keras import layers, models

# Project configuration
IMAGE_SIZE = 224
NUM_CHANNELS = 3

# Read training dataset to identify disease classes
train_df = pd.read_csv("dataset/processed/train.csv")
class_names = sorted(train_df["label"].unique())
NUM_CLASSES = len(class_names)

print("Number of disease classes:", NUM_CLASSES)
print("Classes:", class_names)

# Build CNN architecture
model = models.Sequential([
    layers.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, NUM_CHANNELS)),

    # First convolution block
    layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
    layers.MaxPooling2D((2, 2)),

    # Second convolution block
    layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
    layers.MaxPooling2D((2, 2)),

    # Third convolution block
    layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
    layers.MaxPooling2D((2, 2)),

    # Fourth convolution block
    layers.Conv2D(256, (3, 3), activation="relu", padding="same"),
    layers.MaxPooling2D((2, 2)),

    # Classification layers
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.5),
    layers.Dense(NUM_CLASSES, activation="softmax")
])

# Configure model
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Display architecture
model.summary()

# Save model architecture
Path("models").mkdir(exist_ok=True)
model.save("models/agrivision_model.keras")

print("\nCNN model created successfully!")
print("Model saved in models/agrivision_model.keras")
