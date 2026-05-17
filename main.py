"""
Image Classifier — FastAPI + MobileNetV2 (ImageNet)
Upload an image, get the top-5 predicted categories with confidence scores.
"""

import io
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import (
    MobileNetV2,
    preprocess_input,
    decode_predictions,
)

# ----- Setup -----
app = FastAPI(title="Image Classifier", description="Classify images into ImageNet categories")

BASE_DIR = Path(__file__).resolve().parent
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
templates = Jinja2Templates(directory=BASE_DIR / "templates")

# Load model once at startup (cached). Downloads on first run (~14MB).
print("Loading MobileNetV2 (ImageNet weights)...")
model = MobileNetV2(weights="imagenet")
print("Model ready.")

ALLOWED_TYPES = {"image/jpeg", "image/jpg", "image/png", "image/webp", "image/bmp"}
MAX_BYTES = 10 * 1024 * 1024  # 10MB


def classify(image_bytes: bytes, top_k: int = 5):
    """Run a single image through MobileNetV2 and return top-k predictions."""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB").resize((224, 224))
    arr = np.expand_dims(np.array(img), axis=0).astype("float32")
    arr = preprocess_input(arr)

    preds = model.predict(arr, verbose=0)
    decoded = decode_predictions(preds, top=top_k)[0]

    # decoded items look like: (wordnet_id, label, confidence)
    return [
        {
            "label": label.replace("_", " "),
            "confidence": float(confidence),
            "percent": round(float(confidence) * 100, 2),
        }
        for (_wnid, label, confidence) in decoded
    ]


# ----- Routes -----
@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {file.content_type}. Use JPG, PNG, WEBP, or BMP.",
        )

    contents = await file.read()
    if len(contents) > MAX_BYTES:
        raise HTTPException(status_code=400, detail="File too large (max 10MB).")

    try:
        predictions = classify(contents)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Classification failed: {e}")

    return JSONResponse(
        {
            "filename": file.filename,
            "predictions": predictions,
            "top_prediction": predictions[0],
        }
    )


@app.get("/health")
async def health():
    return {"status": "ok", "model": "MobileNetV2", "classes": 1000}


if __name__ == "__main__":
    import os
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))
