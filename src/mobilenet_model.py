import tensorflow as tf
import pandas as pd
from pathlib import Path

train_df = pd.read_csv("dataset/processed/train.csv")
class_names = sorted(train_df["label"].unique())
num_classes = len(class_names)

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False

inputs = tf.keras.Input(shape=(224, 224, 3))

x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs * 255.0)
x = base_model(x, training=False)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.3)(x)

outputs = tf.keras.layers.Dense(
    num_classes,
    activation="softmax"
)(x)

model = tf.keras.Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

Path("models").mkdir(exist_ok=True)
model.save("models/agrivision_mobilenetv2.keras")

print("\nMobileNetV2 model created successfully!")
print("Number of classes:", num_classes)
