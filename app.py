from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
import pandas as pd
import sqlite3
import uuid
from pathlib import Path
from werkzeug.utils import secure_filename
from src.recommendations import get_recommendation
from src.severity import estimate_severity
from src.gradcam import generate_gradcam

app = Flask(__name__)

app.config["UPLOAD_FOLDER"] = "static/uploads"
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024

Path(app.config["UPLOAD_FOLDER"]).mkdir(parents=True, exist_ok=True)
Path("database").mkdir(parents=True, exist_ok=True)

DATABASE = "database/agrivision.db"

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}

# Initialize database
def initialize_database():
    connection = sqlite3.connect(DATABASE)
    connection.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            image_name TEXT NOT NULL,
            crop TEXT NOT NULL,
            disease TEXT NOT NULL,
            status TEXT NOT NULL,
            confidence REAL NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    connection.commit()
    connection.close()

initialize_database()

# Load trained model
model = tf.keras.models.load_model("models/agrivision_best.keras")

train_df = pd.read_csv("dataset/processed/train.csv")
CLASS_NAMES = sorted(train_df["label"].unique())


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def save_prediction(image_name, result):
    connection = sqlite3.connect(DATABASE)

    connection.execute("""
        INSERT INTO predictions
        (image_name, crop, disease, status, confidence,
         affected_area, severity)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (
        image_name,
        result["crop"],
        result["disease"],
        result["status"],
        result["confidence"],
        result["affected_area"],
        result["severity"]
    ))

    connection.commit()
    connection.close()


def predict_disease(image_path):
    image = tf.keras.utils.load_img(image_path, target_size=(224, 224))
    image_array = tf.keras.utils.img_to_array(image) / 255.0
    image_array = np.expand_dims(image_array, axis=0)

    predictions = model.predict(image_array, verbose=0)[0]
    index = int(np.argmax(predictions))

    predicted_class = CLASS_NAMES[index]
    crop, disease = predicted_class.split("___", 1)

    confidence = float(predictions[index]) * 100
    disease = disease.replace("_", " ")

    status = "Healthy" if disease.lower() == "healthy" else "Disease Detected"

    return {
        "crop": crop,
        "disease": disease,
        "status": status,
        "confidence": round(confidence, 2)
    }


@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    image_url = None
    gradcam_url = None
    recommendation = None
    error = None

    if request.method == "POST":
        file = request.files.get("leaf_image")

        if not file or file.filename == "":
            error = "Please select an image."

        elif not allowed_file(file.filename):
            error = "Upload JPG, JPEG or PNG images only."

        else:
            original_name = secure_filename(file.filename)
            filename = f"{uuid.uuid4().hex}_{original_name}"

            save_path = Path(app.config["UPLOAD_FOLDER"]) / filename
            file.save(save_path)

            result = predict_disease(str(save_path))
            recommendation = get_recommendation(result["disease"])
            severity_result = estimate_severity(str(save_path))
            result.update(severity_result)

            gradcam_path = generate_gradcam(str(save_path))
            gradcam_url = "/" + gradcam_path.replace("\\", "/")

            # Save prediction to SQLite
            save_prediction(filename, result)

            image_url = "/" + str(save_path).replace("\\", "/")

    return render_template(
        "index.html",
        result=result,
        image_url=image_url,
        gradcam_url=gradcam_url,
        recommendation=recommendation,
        error=error
    )



@app.route("/history")
def history():
    connection = sqlite3.connect(DATABASE)

    predictions = connection.execute("""
        SELECT id, image_name, crop, disease, status, confidence,
               created_at, affected_area, severity
        FROM predictions
        ORDER BY id DESC
    """).fetchall()

    connection.close()

    return render_template(
        "history.html",
        predictions=predictions
    )



@app.route("/dashboard")
def dashboard():
    connection = sqlite3.connect(DATABASE)

    total = connection.execute(
        "SELECT COUNT(*) FROM predictions"
    ).fetchone()[0]

    healthy = connection.execute(
        "SELECT COUNT(*) FROM predictions WHERE status = 'Healthy'"
    ).fetchone()[0]

    diseased = total - healthy

    average = connection.execute(
        "SELECT AVG(confidence) FROM predictions"
    ).fetchone()[0] or 0

    distribution = connection.execute("""
        SELECT disease, COUNT(*)
        FROM predictions
        GROUP BY disease
        ORDER BY COUNT(*) DESC
    """).fetchall()

    crop_distribution = connection.execute("""
        SELECT crop, COUNT(*)
        FROM predictions
        GROUP BY crop
        ORDER BY COUNT(*) DESC
    """).fetchall()

    recent_predictions = connection.execute("""
        SELECT image_name, crop, disease, status, confidence, created_at
        FROM predictions
        ORDER BY id DESC
        LIMIT 5
    """).fetchall()

    connection.close()

    return render_template(
        "dashboard.html",
        total=total,
        healthy=healthy,
        diseased=diseased,
        average=round(average, 2),
        labels=[row[0] for row in distribution],
        values=[row[1] for row in distribution],
        recent_predictions=recent_predictions,
        crop_labels=[row[0] for row in crop_distribution],
        crop_values=[row[1] for row in crop_distribution]
    )


if __name__ == "__main__":
    import os
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
