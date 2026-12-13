import tensorflow as tf
import pandas as pd
import numpy as np
from sklearn.metrics import classification_report, accuracy_score

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32

test_df = pd.read_csv("dataset/processed/test.csv")

class_names = sorted(test_df["label"].unique())
class_to_index = {name: i for i, name in enumerate(class_names)}

def load_image(path, label):
    image = tf.io.read_file(path)
    image = tf.io.decode_image(image, channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, IMAGE_SIZE)
    image = tf.cast(image, tf.float32) / 255.0
    return image, label

paths = test_df["image_path"].astype(str).values
labels = test_df["label"].map(class_to_index).values

dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
dataset = dataset.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
dataset = dataset.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

model = tf.keras.models.load_model(
    "models/agrivision_mobilenetv2_best.keras"
)

loss, accuracy = model.evaluate(dataset)

print("\nMOBILENETV2 TEST RESULTS")
print("Test Loss:", round(loss, 4))
print("Test Accuracy:", round(accuracy * 100, 2), "%")

predictions = model.predict(dataset, verbose=1)
predicted_labels = np.argmax(predictions, axis=1)

print("\nCLASSIFICATION REPORT")
print(classification_report(
    labels,
    predicted_labels,
    labels=list(range(len(class_names))),
    target_names=class_names,
    zero_division=0
))

print("Evaluation completed!")
