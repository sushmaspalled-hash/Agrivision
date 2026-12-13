import tensorflow as tf
import numpy as np
import cv2
from pathlib import Path

MODEL_PATH = "models/agrivision_best.keras"

model = tf.keras.models.load_model(MODEL_PATH)

# Explicitly build the model
dummy_input = tf.zeros((1, 224, 224, 3))
model(dummy_input, training=False)

def generate_gradcam(image_path):

    image = tf.keras.utils.load_img(
        image_path,
        target_size=(224, 224)
    )

    image_array = tf.keras.utils.img_to_array(image) / 255.0
    input_tensor = tf.expand_dims(image_array, axis=0)

    grad_model = tf.keras.Model(
        inputs=model.inputs,
        outputs=[
            model.get_layer("conv2d_3").output,
            model.outputs[0]
        ]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(
            input_tensor,
            training=False
        )

        class_index = tf.argmax(predictions[0])
        loss = predictions[:, class_index]

    gradients = tape.gradient(loss, conv_outputs)

    if gradients is None:
        raise RuntimeError("Gradients could not be calculated.")

    weights = tf.reduce_mean(gradients, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]

    heatmap = tf.reduce_sum(
        conv_outputs * weights,
        axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)
    heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-8)

    heatmap = heatmap.numpy()
    heatmap = cv2.resize(heatmap, (224, 224))

    original = cv2.imread(str(image_path))
    original = cv2.resize(original, (224, 224))

    colored_heatmap = cv2.applyColorMap(
        np.uint8(255 * heatmap),
        cv2.COLORMAP_JET
    )

    overlay = cv2.addWeighted(
        original, 0.6,
        colored_heatmap, 0.4,
        0
    )

    output_path = Path("static/uploads") / (
        Path(image_path).stem + "_gradcam.jpg"
    )

    cv2.imwrite(str(output_path), overlay)

    return str(output_path)


if __name__ == "__main__":

    images = [
        p for p in Path("static/uploads").glob("*")
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        and "_gradcam" not in p.stem
    ]

    if images:
        result = generate_gradcam(images[-1])
        print("Grad-CAM generated:", result)
    else:
        print("Upload a leaf image first.")
