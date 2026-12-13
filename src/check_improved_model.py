import tensorflow as tf
import pandas as pd

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32

df = pd.read_csv("dataset/processed/validation.csv")
class_names = sorted(pd.read_csv("dataset/processed/train.csv")["label"].unique())
class_to_index = {name: i for i, name in enumerate(class_names)}

def load_image(path, label):
    image = tf.io.read_file(path)
    image = tf.io.decode_image(image, channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, IMAGE_SIZE)
    image = tf.cast(image, tf.float32) / 255.0
    return image, label

paths = df["image_path"].astype(str).values
labels = df["label"].map(class_to_index).values

dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
dataset = dataset.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
dataset = dataset.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

model = tf.keras.models.load_model(
    "models/agrivision_improved_best.keras"
)

loss, accuracy = model.evaluate(dataset)

print("\nSAVED IMPROVED MODEL RESULTS")
print("Validation accuracy:", round(accuracy * 100, 2), "%")
print("Validation loss:", round(loss, 4))
