"""
Flask REST API — Currency Recognition Inference Server

Endpoints:
  POST /predict         — accepts multipart/form-data with 'image' file
  POST /predict_base64  — accepts JSON { "image": "<base64>" }
  GET  /health          — health check
  GET  /classes         — list all known classes

Run:
  python app.py
"""
import base64
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image

from config import FLASK_HOST, FLASK_PORT, MAX_CONTENT_LENGTH, MODELS_DIR
from data_pipeline import preprocess_pil_image
from fallback_model import load_best_model_for_inference
from gradcam import generate_gradcam_b64

app = Flask(__name__)
CORS(app)
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH

# ---------------------------------------------------------------------------
# Load model at startup
# ---------------------------------------------------------------------------
print("Loading model ...")
try:
    MODEL, CLASS_TO_IDX, MODEL_NAME = load_best_model_for_inference(MODELS_DIR)
    IDX_TO_CLASS = {v: k for k, v in CLASS_TO_IDX.items()}
    DEVICE = (torch.device("cuda") if torch.cuda.is_available()
              else torch.device("mps") if torch.backends.mps.is_available()
              else torch.device("cpu"))
    MODEL = MODEL.to(DEVICE)
    MODEL.eval()
    print(f"Model loaded: {MODEL_NAME} | device={DEVICE} | classes={len(CLASS_TO_IDX)}")
except FileNotFoundError as e:
    print(f"ERROR: {e}")
    print("The API will return 503 until a model is trained.")
    MODEL = None
    CLASS_TO_IDX = {}
    IDX_TO_CLASS = {}
    DEVICE = torch.device("cpu")
    MODEL_NAME = None


# ---------------------------------------------------------------------------
# Inference helper
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_inference(pil_image: Image.Image, include_gradcam: bool = True):
    if MODEL is None:
        return None

    tensor = preprocess_pil_image(pil_image).to(DEVICE)
    outputs = MODEL(tensor)
    probs = torch.softmax(outputs, dim=1).cpu().numpy()[0]
    top_k = 5
    top_indices = np.argsort(probs)[::-1][:top_k]

    predictions = []
    for idx in top_indices:
        cls_name = IDX_TO_CLASS.get(int(idx), f"class_{idx}")
        # Parse "dataset__ClassName" format for display
        parts = cls_name.split("__", 1)
        display_name = parts[1] if len(parts) == 2 else cls_name
        dataset = parts[0] if len(parts) == 2 else "unknown"
        predictions.append({
            "class":       cls_name,
            "label":       display_name,
            "dataset":     dataset,
            "confidence":  round(float(probs[idx]), 4),
            "percentage":  round(float(probs[idx]) * 100, 2),
        })

    result = {
        "model":       MODEL_NAME,
        "prediction":  predictions[0]["label"],
        "confidence":  predictions[0]["confidence"],
        "percentage":  predictions[0]["percentage"],
        "top_5":       predictions,
        "gradcam_b64": "",
    }

    if include_gradcam:
        try:
            result["gradcam_b64"] = generate_gradcam_b64(
                MODEL, MODEL_NAME, tensor,
                target_class=int(top_indices[0]),
                device=DEVICE,
            )
        except Exception as exc:
            result["gradcam_b64"] = ""
            result["gradcam_error"] = str(exc)

    return result


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status":  "ok" if MODEL is not None else "no_model",
        "model":   MODEL_NAME,
        "classes": len(CLASS_TO_IDX),
        "device":  str(DEVICE),
    })


@app.route("/classes", methods=["GET"])
def list_classes():
    classes = [{"id": v, "name": k} for k, v in CLASS_TO_IDX.items()]
    return jsonify({"classes": classes, "total": len(classes)})


@app.route("/predict", methods=["POST"])
def predict():
    if MODEL is None:
        return jsonify({"error": "No model loaded. Run train.py first."}), 503

    if "image" not in request.files:
        return jsonify({"error": "No image file in request. "
                        "Send multipart/form-data with key 'image'."}), 400

    file = request.files["image"]
    include_gradcam = request.form.get("gradcam", "true").lower() == "true"

    try:
        pil_image = Image.open(file.stream).convert("RGB")
    except Exception as e:
        return jsonify({"error": f"Could not open image: {e}"}), 400

    result = run_inference(pil_image, include_gradcam=include_gradcam)
    return jsonify(result)


@app.route("/predict_base64", methods=["POST"])
def predict_base64():
    if MODEL is None:
        return jsonify({"error": "No model loaded. Run train.py first."}), 503

    data = request.get_json(silent=True)
    if not data or "image" not in data:
        return jsonify({"error": "JSON body must contain 'image' (base64 string)."}), 400

    include_gradcam = data.get("gradcam", True)

    try:
        img_bytes = base64.b64decode(data["image"])
        pil_image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    except Exception as e:
        return jsonify({"error": f"Could not decode image: {e}"}), 400

    result = run_inference(pil_image, include_gradcam=include_gradcam)
    return jsonify(result)


# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app.run(host=FLASK_HOST, port=FLASK_PORT, debug=False)
