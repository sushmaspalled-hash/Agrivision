import cv2
import numpy as np

path = r"D:\Agrivision\dataset\raw\color\Tomato___Early_blight\0012b9d2-2130-4a06-a834-b1f3af34f57e___RS_Erly.B 8389.JPG"

image = cv2.imread(path)

if image is None:
    print("Image loading failed!")
else:
    print("Original image shape:", image.shape)

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (224, 224))
    image = image.astype(np.float32) / 255.0

    print("Processed image shape:", image.shape)
    print("Minimum pixel value:", image.min())
    print("Maximum pixel value:", image.max())
    print("Preprocessing successful!")
