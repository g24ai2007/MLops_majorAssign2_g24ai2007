# app.py
"""
Flask app to upload an image and classify it using savedmodel.pth (DecisionTreeClassifier trained on Olivetti).
Input images should be face-like; app will convert to grayscale, resize to 64x64 and flatten.
"""
import io
import os
from flask import Flask, request, render_template, redirect, url_for, flash
import joblib
import numpy as np
from PIL import Image, ImageOps

MODEL_FILENAME = "savedmodel.pth"
META_FILENAME = "savedmodel_meta.pth"
IMAGE_SIZE = (64, 64)  # Olivetti faces are 64x64

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET", "change_this_secret_for_prod")

def load_model():
    model = joblib.load(MODEL_FILENAME)
    meta = {}
    try:
        meta = joblib.load(META_FILENAME)
    except Exception:
        pass
    return model, meta

MODEL, META = None, None
def ensure_model_loaded():
    global MODEL, META
    if MODEL is None or META is None:
        MODEL, META = load_model()

def preprocess_image(file_stream):
    # Read into PIL
    image = Image.open(io.BytesIO(file_stream.read()))
    # Convert to grayscale
    image = ImageOps.grayscale(image)
    # Resize to 64x64 (Olvitti)
    image = image.resize(IMAGE_SIZE)
    # Convert to numpy float64 scaled like Olivetti (they are in [0,1])
    arr = np.array(image).astype("float32") / 255.0
    # Flatten to shape (4096,)
    flat = arr.flatten()
    return flat

@app.route("/", methods=["GET", "POST"])
def index():
    ensure_model_loaded()
    if request.method == "POST":
        if "image" not in request.files:
            flash("No file part", "danger")
            return redirect(request.url)
        file = request.files["image"]
        if file.filename == "":
            flash("No selected file", "danger")
            return redirect(request.url)
        try:
            x = preprocess_image(file)
            # Olivetti samples are shape (4096,) and in same scale; ensure dtype
            x = x.reshape(1, -1)
            pred = MODEL.predict(x)[0]
            flash(f"Predicted class (person id): {int(pred)}", "success")
            return render_template("index.html", prediction=int(pred))
        except Exception as e:
            flash(f"Error processing image: {e}", "danger")
            return redirect(request.url)
    return render_template("index.html", prediction=None)

if __name__ == "__main__":
    ensure_model_loaded()
    app.run(host="0.0.0.0", port=5000)
