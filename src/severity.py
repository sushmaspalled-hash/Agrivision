import cv2
import numpy as np


def estimate_severity(image_path):
    """
    Estimates visibly discolored leaf area using HSV color segmentation.
    This is an experimental image-based estimate, not a validated
    agricultural disease-severity measurement.
    """

    image = cv2.imread(str(image_path))

    if image is None:
        return {
            "affected_area": 0,
            "severity": "Unable to analyze"
        }

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Identify likely leaf pixels using green, yellow and brown tones.
    leaf_mask = cv2.inRange(
        hsv,
        np.array([10, 25, 20]),
        np.array([100, 255, 255])
    )

    # Identify visibly discolored regions.
    brown_mask = cv2.inRange(
        hsv,
        np.array([5, 40, 20]),
        np.array([35, 255, 220])
    )

    # Restrict discoloration to the detected leaf region.
    affected_mask = cv2.bitwise_and(
        brown_mask,
        leaf_mask
    )

    leaf_pixels = cv2.countNonZero(leaf_mask)
    affected_pixels = cv2.countNonZero(affected_mask)

    if leaf_pixels == 0:
        return {
            "affected_area": 0,
            "severity": "Unable to analyze"
        }

    percentage = (affected_pixels / leaf_pixels) * 100
    percentage = round(min(percentage, 100), 2)

    if percentage < 10:
        severity = "Low"
    elif percentage < 30:
        severity = "Moderate"
    else:
        severity = "High"

    return {
        "affected_area": percentage,
        "severity": severity
    }
