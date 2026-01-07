import io
from typing import List

import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from PIL import Image

from ultralytics import YOLO

# ===================== CONFIG =====================

MODEL_WEIGHTS = "models/apple_logo_v2.pt"
CONF_THRES = 0.10
IOU_THRES  = 0.45
DEVICE = "cpu"

# ==================================================

app = FastAPI(
    title="Apple Logo Detection API",
    description="Detects Apple logos in images and returns bounding boxes.",
    version="1.0.0",
)

# Загружаем модель один раз при старте
model = YOLO(MODEL_WEIGHTS)


@app.post("/detect")
async def detect_logo(file: UploadFile = File(...)):
    if file.content_type not in {
        "image/jpeg",
        "image/png",
        "image/bmp",
        "image/webp",
    }:
        raise HTTPException(status_code=400, detail="Unsupported image format")

    try:
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image file")

    img_np = np.array(image)

    results = model.predict(
        source=img_np,
        conf=CONF_THRES,
        iou=IOU_THRES,
        device=DEVICE,
        verbose=False,
    )

    detections: List[dict] = []

    if results and results[0].boxes is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        scores = results[0].boxes.conf.cpu().numpy()

        for box, score in zip(boxes, scores):
            x1, y1, x2, y2 = box.tolist()
            detections.append(
                {
                    "bbox": [int(x1), int(y1), int(x2), int(y2)],
                    "confidence": float(score),
                }
            )

    return JSONResponse(content={"detections": detections})


@app.get("/health")
def health():
    return {"status": "ok"}
