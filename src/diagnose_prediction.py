import tensorflow as tf
import pandas as pd
import numpy as np

IMAGE_PATH = r"D:\Agrivision\dataset\raw\color\Tomato___Early_blight\0012b9d2-2130-4a06-a834-b1f3af34f57e___RS_Erly.B 8389.JPG"

df = pd.read_csv("dataset/processed/train.csv")
class_names = sorted(df["label"].unique())

model = tf.keras.models.load_model("models/agrivision_best.keras")

image = tf.keras.utils.load_img(IMAGE_PATH, target_size=(224, 224))
image = tf.keras.utils.img_to_array(image)
image = image / 255.0
image = np.expand_dims(image, axis=0)

predictions = model.predict(image, verbose=0)[0]

top_indices = np.argsort(predictions)[-5:][::-1]

print("\nTOP 5 MODEL PREDICTIONS")
print("----------------------")

for index in top_indices:
    print(f"{class_names[index]}: {predictions[index] * 100:.2f}%")
