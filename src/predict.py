import tensorflow as tf
import numpy as np
import pandas as pd
from pathlib import Path

IMAGE_SIZE = (224, 224)

train_df = pd.read_csv("dataset/processed/train.csv")
CLASS_NAMES = sorted(train_df["label"].unique())

model = tf.keras.models.load_model("models/agrivision_best.keras")

def predict_disease(image_path):

    image = tf.keras.utils.load_img(
        image_path,
        target_size=IMAGE_SIZE
    )

    image_array = tf.keras.utils.img_to_array(image)
    image_array = image_array / 255.0
    image_array = np.expand_dims(image_array, axis=0)

    predictions = model.predict(image_array, verbose=0)

    predicted_index = np.argmax(predictions[0])
    predicted_class = CLASS_NAMES[predicted_index]
    confidence = float(predictions[0][predicted_index]) * 100

    crop, disease = predicted_class.split("___", 1)

    status = "Healthy" if disease.lower() == "healthy" else "Disease Detected"

    return {
        "crop": crop,
        "disease": disease,
        "status": status,
        "confidence": round(confidence, 2)
    }

if __name__ == "__main__":
    image_path = input("Enter leaf image path: ").strip().strip('"')

    if Path(image_path).is_file():
        result = predict_disease(image_path)

        print("\nAGRIVISION PREDICTION")
        print("--------------------")
        print("Crop:", result["crop"])
        print("Disease:", result["disease"])
        print("Status:", result["status"])
        print("Confidence:", str(result["confidence"]) + "%")
    else:
        print("Image file not found!")
