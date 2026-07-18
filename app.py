from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
from PIL import Image
import base64
import io
import os

# Ensure correct template path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
template_dir = os.path.join(BASE_DIR, "templates")

app = Flask(__name__, template_folder=template_dir)

# Load model
model = tf.keras.models.load_model("fine_tuned_blood_cell_model.keras", compile=False)

# ⚠️ Make sure this matches your training order
classes = ["eosinophil", "lymphocyte", "monocyte", "neutrophil"]

def preprocess(img):
    img = img.resize((128, 128))
    img = np.array(img) / 255.0
    img = np.expand_dims(img, axis=0)
    return img

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    confidence = None
    img_data = None

    if request.method == "POST":
        file = request.files.get("image")

        if file:
            img = Image.open(file)

            # Convert image to display
            buffered = io.BytesIO()
            img.save(buffered, format="PNG")
            img_data = base64.b64encode(buffered.getvalue()).decode()

            # Prediction
            processed = preprocess(img)
            pred = model.predict(processed)

            class_index = np.argmax(pred)
            confidence = float(np.max(pred)) * 100
            prediction = classes[class_index]

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        img_data=img_data
    )

if __name__ == "__main__":
    app.run(debug=True)