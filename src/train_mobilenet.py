import pandas as pd
import tensorflow as tf
from pathlib import Path

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 10

train_df = pd.read_csv("dataset/processed/train.csv")
val_df = pd.read_csv("dataset/processed/validation.csv")

class_names = sorted(train_df["label"].unique())
class_to_index = {name: i for i, name in enumerate(class_names)}

def load_image(path, label):
    image = tf.io.read_file(path)
    image = tf.io.decode_image(image, channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, IMAGE_SIZE)
    image = tf.cast(image, tf.float32) / 255.0
    return image, label

def create_dataset(df, shuffle=False):
    paths = df["image_path"].astype(str).values
    labels = df["label"].map(class_to_index).values

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)

    if shuffle:
        ds = ds.shuffle(1000)

    return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

train_dataset = create_dataset(train_df, shuffle=True)
val_dataset = create_dataset(val_df)

model = tf.keras.models.load_model(
    "models/agrivision_mobilenetv2.keras"
)

Path("models").mkdir(exist_ok=True)

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        "models/agrivision_mobilenetv2_best.keras",
        monitor="val_accuracy",
        save_best_only=True,
        mode="max"
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True
    )
]

print("Starting MobileNetV2 training...")

history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=EPOCHS,
    callbacks=callbacks
)

model.save("models/agrivision_mobilenetv2_trained.keras")

print("\nMobileNetV2 training completed!")
print("Best model: models/agrivision_mobilenetv2_best.keras")
print("Final model: models/agrivision_mobilenetv2_trained.keras")
