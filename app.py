from flask import Flask, render_template, request
import os
import numpy as np
from tensorflow.keras.models import load_model
from utils.preprocess import preprocess_image

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
MODEL_PATH = "models/model.h5"

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

model = load_model(MODEL_PATH)
classes = ["covid", "normal", "pneumonia"]


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    confidence = None
    probs = None
    img_path = None
    selected_filename = "No file selected"

    if request.method == "POST":
        if "file" in request.files:
            file = request.files["file"]

            if file and file.filename != "":
                selected_filename = file.filename

                filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
                file.save(filepath)

                img_path = filepath.replace("\\", "/")

                img = preprocess_image(filepath)
                pred = model.predict(img, verbose=0)[0]
                class_index = int(np.argmax(pred))

                pred = model.predict(img, verbose=0)[0]
                class_index = int(np.argmax(pred))

                print("Raw prediction:", pred)
                print("Predicted index:", class_index)
                print("Predicted class:", classes[class_index])

                prediction = classes[class_index].capitalize()
                if prediction.lower() == "covid":
                    prediction = "COVID"

                confidence = round(float(pred[class_index]) * 100, 2)
                probs = [round(float(p) * 100, 2) for p in pred]

    return render_template(
    "index.html",
    prediction=prediction,
    confidence=confidence,
    probs=probs,
    img_path=img_path,
    selected_filename=selected_filename
)


if __name__ == "__main__":
    app.run(debug=True)