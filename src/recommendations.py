RECOMMENDATIONS = {
    "Early blight": {
        "description": "A fungal disease that commonly affects tomato and potato plants.",
        "symptoms": "Dark brown spots, often with concentric rings, yellowing and leaf drop.",
        "management": [
            "Remove and dispose of infected leaves.",
            "Avoid overhead irrigation.",
            "Maintain proper spacing and air circulation.",
            "Use locally approved fungicides according to label instructions."
        ]
    },

    "Late blight": {
        "description": "A serious disease caused by Phytophthora infestans.",
        "symptoms": "Water-soaked leaf lesions that turn brown, sometimes with white growth underneath.",
        "management": [
            "Remove infected plant material.",
            "Avoid prolonged leaf wetness.",
            "Improve air circulation.",
            "Seek local agricultural advice about approved disease-control products."
        ]
    },

    "Bacterial spot": {
        "description": "A bacterial disease affecting leaves and fruits.",
        "symptoms": "Small dark spots, sometimes surrounded by yellow areas.",
        "management": [
            "Remove severely infected plant material.",
            "Avoid handling wet plants.",
            "Use disease-free seeds and seedlings.",
            "Follow local agricultural recommendations for disease management."
        ]
    },

    "Septoria leaf spot": {
        "description": "A fungal disease commonly affecting tomato foliage.",
        "symptoms": "Small circular spots with gray centres and dark margins.",
        "management": [
            "Remove infected lower leaves.",
            "Avoid overhead watering.",
            "Keep plants properly spaced.",
            "Remove crop debris after harvest."
        ]
    },

    "Leaf Mold": {
        "description": "A fungal disease that commonly affects tomato leaves in humid conditions.",
        "symptoms": "Yellow patches on upper leaf surfaces and olive-green growth underneath.",
        "management": [
            "Improve ventilation.",
            "Reduce humidity around plants.",
            "Remove infected leaves.",
            "Avoid wetting foliage during irrigation."
        ]
    },

    "healthy": {
        "description": "The model identified no disease among its supported classes.",
        "symptoms": "No disease-specific symptoms identified by the model.",
        "management": [
            "Continue regular crop monitoring.",
            "Maintain balanced irrigation.",
            "Provide appropriate nutrients.",
            "Inspect leaves regularly for changes."
        ]
    }
}

def get_recommendation(disease):
    return RECOMMENDATIONS.get(
        disease,
        {
            "description": "Information for this disease is not yet available.",
            "symptoms": "Consult an agricultural expert for confirmation.",
            "management": [
                "Monitor the affected plant.",
                "Avoid spreading potentially infected plant material.",
                "Seek advice from a local agricultural extension officer."
            ]
        }
    )
