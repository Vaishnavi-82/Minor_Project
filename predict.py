import os
import numpy as np
from tensorflow.keras.models import load_model
from utils.preprocess import preprocess_image

MODEL_PATH = os.path.join("models", "model.h5")
CLASS_NAMES = ["covid", "normal", "pneumonia"]

model = load_model(MODEL_PATH)


def predict_xray(image_path):
    img_array = preprocess_image(image_path)
    prediction = model.predict(img_array, verbose=0)[0]

    predicted_index = int(np.argmax(prediction))
    predicted_class = CLASS_NAMES[predicted_index]
    confidence = float(prediction[predicted_index] * 100)

    probabilities = {
        "COVID": round(float(prediction[0] * 100), 2),
        "Normal": round(float(prediction[1] * 100), 2),
        "Pneumonia": round(float(prediction[2] * 100), 2)
    }

    display_class = predicted_class.capitalize()
    if predicted_class == "covid":
        display_class = "COVID"

    return display_class, round(confidence, 2), probabilities