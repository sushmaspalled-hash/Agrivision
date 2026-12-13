import pandas as pd
import tensorflow as tf
import numpy as np
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32

# Load test dataset
test_df = pd.read_csv("dataset/processed/test.csv")

class_names = sorted(test_df["label"].unique())
class_to_index = {name: index for index, name in enumerate(class_names)}

def load_image(image_path, label):
    image = tf.io.read_file(image_path)
    image = tf.io.decode_image(image, channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, IMAGE_SIZE)
    image = tf.cast(image, tf.float32) / 255.0
    return image, label

paths = test_df["image_path"].astype(str).values
labels = test_df["label"].map(class_to_index).values

test_dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
test_dataset = test_dataset.map(
    load_image,
    num_parallel_calls=tf.data.AUTOTUNE
)
test_dataset = test_dataset.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

# Load best trained model
model = tf.keras.models.load_model("models/agrivision_best.keras")

# Evaluate
loss, accuracy = model.evaluate(test_dataset)

print("\nTEST RESULTS")
print("Test Loss:", round(loss, 4))
print("Test Accuracy:", round(accuracy * 100, 2), "%")

# Generate predictions
predictions = model.predict(test_dataset)
predicted_labels = np.argmax(predictions, axis=1)

print("\nCLASSIFICATION REPORT")
print(classification_report(
    labels,
    predicted_labels,
    labels=list(range(len(class_names))),
    target_names=class_names,
    zero_division=0
))

# Confusion matrix
cm = confusion_matrix(labels, predicted_labels)

Path("reports").mkdir(exist_ok=True)
pd.DataFrame(
    cm,
    index=class_names,
    columns=class_names
).to_csv("reports/confusion_matrix.csv")

print("Confusion matrix saved to reports/confusion_matrix.csv")
