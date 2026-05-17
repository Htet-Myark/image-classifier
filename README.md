# Image Classifier — FastAPI + MobileNetV2

A web app that classifies uploaded images into 1,000 ImageNet categories using a pretrained MobileNetV2 model. Drag-and-drop UI, top-5 predictions with confidence bars.

## Stack
- **Backend:** FastAPI + Uvicorn
- **Model:** MobileNetV2 (TensorFlow/Keras, ImageNet weights, ~14MB)
- **Frontend:** Vanilla HTML/CSS/JS (no build step)

## Setup

```bash
# 1. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate          # macOS/Linux
# venv\Scripts\activate           # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the app
python main.py
```

Then open **http://localhost:8000** in your browser.

On first run, TensorFlow downloads the MobileNetV2 weights (~14MB) — gives the boot a few seconds.

## How it works

1. User uploads an image (JPG/PNG/WEBP/BMP, max 10MB).
2. Backend resizes it to 224×224, normalizes with `preprocess_input`, runs through MobileNetV2.
3. `decode_predictions` maps the raw output back to ImageNet labels.
4. Top-5 predictions returned as JSON, rendered with confidence bars.

## Endpoints

| Method | Path       | Description                              |
|--------|------------|------------------------------------------|
| GET    | `/`        | Upload UI                                |
| POST   | `/predict` | Multipart upload, returns predictions    |
| GET    | `/health`  | Health check                             |

Example API call:
```bash
curl -X POST http://localhost:8000/predict \
  -F "file=@cat.jpg"
```

Response:
```json
{
  "filename": "cat.jpg",
  "predictions": [
    {"label": "Egyptian cat", "confidence": 0.78, "percent": 78.0},
    {"label": "tabby", "confidence": 0.12, "percent": 12.0},
    ...
  ],
  "top_prediction": {"label": "Egyptian cat", "confidence": 0.78, "percent": 78.0}
}
```

## Swap models

MobileNetV2 trades a bit of accuracy for speed. To upgrade, change one import in `main.py`:

```python
# More accurate, slightly slower:
from tensorflow.keras.applications.efficientnet import EfficientNetB0, preprocess_input, decode_predictions
model = EfficientNetB0(weights="imagenet")

# Or ResNet50 — heavier but a classic:
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input, decode_predictions
model = ResNet50(weights="imagenet")
```

All three accept 224×224 input.

## Limits

- 1,000 ImageNet classes only — no custom categories without fine-tuning.
- Single image per request.
- The model returns its best guesses; for off-distribution images (e.g. abstract art, screenshots), confidence will be low and labels nonsensical. That's expected.
