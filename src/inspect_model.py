import tensorflow as tf

model = tf.keras.models.load_model("models/agrivision_best.keras")

print("\nAGRIVISION MODEL ARCHITECTURE\n")

for index, layer in enumerate(model.layers):
    print(
        index,
        layer.name,
        layer.__class__.__name__,
        getattr(layer, "output_shape", "Shape unavailable")
    )
