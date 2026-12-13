import tensorflow as tf
import pandas as pd
import numpy as np

IMAGE_PATH = r"D:\Agrivision\dataset\raw\color\Tomato___Early_blight\0012b9d2-2130-4a06-a834-b1f3af34f57e___RS_Erly.B 8389.JPG"

class_names = sorted(
    pd.read_csv("dataset/processed/train.csv")["label"].unique()
)

image = tf.keras.utils.load_img(IMAGE_PATH, target_size=(224, 224))
image = tf.keras.utils.img_to_array(image) / 255.0
image = np.expand_dims(image, axis=0)

models_to_test = {
    "Original CNN": "models/agrivision_best.keras",
    "MobileNetV2": "models/agrivision_mobilenetv2_best.keras"
}

for name, path in models_to_test.items():
    model = tf.keras.models.load_model(path)
    probabilities = model.predict(image, verbose=0)[0]

    top = np.argsort(probabilities)[-3:][::-1]

    print(f"\n{name}")
    print("-" * 30)

    for index in top:
        print(f"{class_names[index]}: {probabilities[index] * 100:.2f}%")
