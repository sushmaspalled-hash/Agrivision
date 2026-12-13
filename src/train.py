import pandas as pd
import tensorflow as tf
from pathlib import Path

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 15

train_df = pd.read_csv("dataset/processed/train.csv")
val_df = pd.read_csv("dataset/processed/validation.csv")

class_names = sorted(train_df["label"].unique())
class_to_index = {name: index for index, name in enumerate(class_names)}

def load_image(image_path, label):
    image = tf.io.read_file(image_path)
    image = tf.io.decode_image(image, channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, IMAGE_SIZE)
    image = tf.cast(image, tf.float32) / 255.0
    return image, label

def create_dataset(dataframe, shuffle=False):
    paths = dataframe["image_path"].astype(str).values
    labels = dataframe["label"].map(class_to_index).values

    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
    dataset = dataset.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)

    if shuffle:
        dataset = dataset.shuffle(1000)

    return dataset.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

train_dataset = create_dataset(train_df, shuffle=True)
val_dataset = create_dataset(val_df)

checkpoint = Path("models/agrivision_best.keras")

if checkpoint.exists():
    print("Resuming from the best saved checkpoint...")
    model = tf.keras.models.load_model(checkpoint, compile=False)
else:
    print("No checkpoint found. Starting from original CNN...")
    model = tf.keras.models.load_model(
        "models/agrivision_model.keras",
        compile=False
    )

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        str(checkpoint),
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

print("\nStarting resumed training...")

history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    initial_epoch=2,
    epochs=EPOCHS,
    callbacks=callbacks
)

model.save("models/agrivision_trained.keras")

print("\nTraining completed successfully!")
print("Best model:", checkpoint)
print("Final model: models/agrivision_trained.keras")
