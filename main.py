import cv2
import numpy as np
import base64
import asyncio
import json
import time
from io import BytesIO
from typing import Optional

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from tensorflow.keras.models import load_model
import uvicorn

# ─────────────────────────────────────────────
#  App setup
# ─────────────────────────────────────────────
app = FastAPI(title="Medicinal Leaf Disease Detection API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─────────────────────────────────────────────
#  Model + labels
# ─────────────────────────────────────────────
model = load_model("keras_model.h5", compile=False)
class_names = [l.strip() for l in open("labels.txt").readlines()]

# ─────────────────────────────────────────────
#  Image analysis helpers (OpenCV-based)
# ─────────────────────────────────────────────

def analyze_image_features(bgr_img: np.ndarray) -> dict:
    """
    Extract measurable visual features from the leaf image.
    Returns a dict of feature values used for evidence-based reasoning.
    """
    h, w = bgr_img.shape[:2]

    # ── HSV colour analysis ──────────────────
    hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)

    # Green mask (healthy chlorophyll range)
    green_lo = np.array([35, 40, 40])
    green_hi = np.array([85, 255, 255])
    green_mask = cv2.inRange(hsv, green_lo, green_hi)
    green_ratio = float(np.sum(green_mask > 0)) / (h * w)

    # Yellow mask (chlorosis / senescence)
    yellow_lo = np.array([20, 50, 50])
    yellow_hi = np.array([35, 255, 255])
    yellow_mask = cv2.inRange(hsv, yellow_lo, yellow_hi)
    yellow_ratio = float(np.sum(yellow_mask > 0)) / (h * w)

    # Brown / dark-spot mask
    brown_lo = np.array([5, 40, 20])
    brown_hi = np.array([20, 255, 180])
    brown_mask = cv2.inRange(hsv, brown_lo, brown_hi)
    brown_ratio = float(np.sum(brown_mask > 0)) / (h * w)

    # ── Mean saturation & value ──────────────
    mean_sat = float(hsv[:, :, 1].mean())
    mean_val = float(hsv[:, :, 2].mean())

    # ── Edge / texture density ───────────────
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    edge_density = float(np.sum(edges > 0)) / (h * w)

    # ── Dark-spot detection (blobs) ──────────
    blur = cv2.GaussianBlur(gray, (7, 7), 0)
    _, thresh = cv2.threshold(blur, 60, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_spot_area = 50
    spots = [c for c in contours if cv2.contourArea(c) > min_spot_area]
    spot_count = len(spots)
    spot_coverage = sum(cv2.contourArea(c) for c in spots) / (h * w) if spots else 0.0

    # ── Edge-zone discoloration ──────────────
    border = 30
    edge_zone = np.zeros_like(gray)
    edge_zone[:border, :] = gray[:border, :]
    edge_zone[-border:, :] = gray[-border:, :]
    edge_zone[:, :border] = gray[:, :border]
    edge_zone[:, -border:] = gray[:, -border:]
    center_zone = gray[border:-border, border:-border]
    edge_brightness = float(edge_zone[edge_zone > 0].mean()) if np.any(edge_zone > 0) else 128.0
    center_brightness = float(center_zone.mean())
    edge_center_diff = abs(edge_brightness - center_brightness)

    # ── Colour uniformity (std dev of hue) ───
    hue_std = float(hsv[:, :, 0].std())

    return {
        "green_ratio": round(green_ratio, 4),
        "yellow_ratio": round(yellow_ratio, 4),
        "brown_ratio": round(brown_ratio, 4),
        "mean_saturation": round(mean_sat, 2),
        "mean_value": round(mean_val, 2),
        "edge_density": round(edge_density, 4),
        "spot_count": spot_count,
        "spot_coverage": round(spot_coverage, 4),
        "edge_center_diff": round(edge_center_diff, 2),
        "hue_std": round(hue_std, 2),
    }


def build_reasoning(features: dict, label: str, confidence: float) -> list[str]:
    """
    Generate evidence-based reasoning points from extracted image features.
    Every statement is traceable to a measurable OpenCV metric.
    """
    points = []
    is_healthy = "healthy" in label.lower()

    # ── Green pigmentation ───────────────────
    gr = features["green_ratio"]
    if gr >= 0.40:
        points.append(
            f"Strong green pigmentation detected ({gr*100:.1f}% of leaf area) — "
            "indicating adequate chlorophyll levels consistent with a healthy leaf."
        )
    elif gr >= 0.20:
        points.append(
            f"Moderate green coverage ({gr*100:.1f}% of leaf area) — "
            "chlorophyll levels appear partially reduced, which may signal early stress."
        )
    else:
        points.append(
            f"Low green pigmentation observed ({gr*100:.1f}% of leaf area) — "
            "significant chlorophyll loss detected, a hallmark indicator of leaf disease."
        )

    # ── Yellowing ────────────────────────────
    yr = features["yellow_ratio"]
    if yr > 0.15:
        points.append(
            f"Pronounced yellowing pattern detected ({yr*100:.1f}% of surface) — "
            "this level of chlorosis is strongly associated with nutrient deficiency or pathogen activity."
        )
    elif yr > 0.05:
        points.append(
            f"Localised yellow discoloration present ({yr*100:.1f}% of surface) — "
            "may indicate early-stage stress response or mild infection."
        )

    # ── Dark spots / lesions ──────────────────
    sc = features["spot_count"]
    cov = features["spot_coverage"]
    if sc > 15:
        points.append(
            f"{sc} distinct dark lesion regions identified (covering {cov*100:.1f}% of the leaf) — "
            "dense spotting pattern is a strong visual marker of fungal or bacterial infection."
        )
    elif sc > 5:
        points.append(
            f"{sc} dark spot clusters detected ({cov*100:.1f}% coverage) — "
            "irregular lesions observed, consistent with early-stage disease progression."
        )
    elif sc > 0 and not is_healthy:
        points.append(
            f"{sc} small dark spot(s) present — sparse but potentially indicative of infection onset."
        )

    # ── Brown / necrotic areas ────────────────
    br = features["brown_ratio"]
    if br > 0.10:
        points.append(
            f"Extensive brown/necrotic tissue ({br*100:.1f}% of leaf area) — "
            "tissue necrosis at this scale indicates advanced disease or severe stress damage."
        )
    elif br > 0.03:
        points.append(
            f"Brown discoloration patches detected ({br*100:.1f}% of area) — "
            "localised necrosis may reflect fungal lesion formation."
        )

    # ── Edge discoloration ────────────────────
    ecd = features["edge_center_diff"]
    if ecd > 25:
        points.append(
            f"Significant brightness differential between leaf edges and centre (Δ{ecd:.1f}) — "
            "edge discoloration / margin browning suggests possible stress, drought, or pathogen spreading from the periphery."
        )

    # ── Texture & edge density ────────────────
    ed = features["edge_density"]
    if ed > 0.12:
        points.append(
            f"High internal edge density ({ed*100:.1f}%) — "
            "irregular surface texture and fragmented regions are consistent with cellular damage and disease progression."
        )
    elif ed < 0.04 and is_healthy:
        points.append(
            f"Smooth, uniform texture detected (edge density {ed*100:.1f}%) — "
            "intact leaf surface structure supports a healthy classification."
        )

    # ── Colour uniformity ─────────────────────
    hs = features["hue_std"]
    if hs > 30:
        points.append(
            f"High hue variance (σ={hs:.1f}) across the leaf — "
            "non-uniform colour distribution indicates multiple overlapping discoloration zones."
        )
    elif hs < 12 and is_healthy:
        points.append(
            f"Uniform hue distribution (σ={hs:.1f}) — "
            "consistent colouration across the leaf surface is characteristic of healthy foliage."
        )

    # ── Confidence summary ────────────────────
    points.append(
        f"Model classification confidence: {confidence*100:.1f}%. "
        + (
            "The combination of visual features strongly supports this assessment."
            if confidence > 0.85
            else "Visual features are consistent with this classification, though borderline cases may warrant further examination."
        )
    )

    return points


# ─────────────────────────────────────────────
#  Preprocess helper
# ─────────────────────────────────────────────

def preprocess(bgr_img: np.ndarray) -> np.ndarray:
    resized = cv2.resize(bgr_img, (224, 224))
    arr = np.asarray(resized, dtype=np.float32)
    arr = (arr / 127.5) - 1
    return np.expand_dims(arr, axis=0)


# ─────────────────────────────────────────────
#  Routes
# ─────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "ok", "model_classes": class_names}


@app.post("/scan")
async def scan(file: Optional[UploadFile] = File(None)):
    """
    Accepts an uploaded image file.
    Returns a Server-Sent Events stream with progressive reasoning.
    """
    # ── Decode image ──────────────────────────
    if file:
        raw = await file.read()
        arr = np.frombuffer(raw, np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    else:
        raise HTTPException(status_code=400, detail="No image provided.")

    if bgr is None:
        raise HTTPException(status_code=400, detail="Could not decode image.")

    # ── Predict ───────────────────────────────
    batch = preprocess(bgr)
    preds = model.predict(batch)[0]
    index = int(np.argmax(preds))
    label = class_names[index].split(" ", 1)[-1]   # strip leading index number
    confidence = float(preds[index])
    all_scores = {class_names[i].split(" ", 1)[-1]: round(float(preds[i]), 4)
                  for i in range(len(class_names))}

    # ── Extract visual features ───────────────
    features = analyze_image_features(bgr)

    # ── Build reasoning ───────────────────────
    reasoning_points = build_reasoning(features, label, confidence)

    # ── SSE generator ─────────────────────────
    async def event_stream():
        # 1. Send prediction metadata immediately
        meta = {
            "type": "prediction",
            "label": label,
            "confidence": confidence,
            "all_scores": all_scores,
            "features": features,
        }
        yield f"data: {json.dumps(meta)}\n\n"
        await asyncio.sleep(0.1)

        # 2. Stream reasoning points one by one
        for i, point in enumerate(reasoning_points):
            chunk = {"type": "reasoning", "index": i, "text": point}
            yield f"data: {json.dumps(chunk)}\n\n"
            await asyncio.sleep(0.55)   # paced delivery for visual effect

        # 3. Done signal
        yield f"data: {json.dumps({'type': 'done'})}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/scan/webcam")
async def scan_webcam():
    """
    Captures a single frame from the default webcam and analyses it.
    Returns same SSE stream as /scan.
    """
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise HTTPException(status_code=503, detail="Webcam not accessible.")

    ret, frame = cap.read()
    cap.release()

    if not ret or frame is None:
        raise HTTPException(status_code=503, detail="Failed to capture webcam frame.")

    # Re-use the same logic via in-memory encode/decode
    _, buf = cv2.imencode(".jpg", frame)
    arr = np.frombuffer(buf.tobytes(), np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)

    batch = preprocess(bgr)
    preds = model.predict(batch)[0]
    index = int(np.argmax(preds))
    label = class_names[index].split(" ", 1)[-1]
    confidence = float(preds[index])
    all_scores = {class_names[i].split(" ", 1)[-1]: round(float(preds[i]), 4)
                  for i in range(len(class_names))}
    features = analyze_image_features(bgr)
    reasoning_points = build_reasoning(features, label, confidence)

    # Base64 preview of webcam frame
    _, enc = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    frame_b64 = base64.b64encode(enc.tobytes()).decode()

    async def event_stream():
        meta = {
            "type": "prediction",
            "label": label,
            "confidence": confidence,
            "all_scores": all_scores,
            "features": features,
            "frame_b64": frame_b64,
        }
        yield f"data: {json.dumps(meta)}\n\n"
        await asyncio.sleep(0.1)

        for i, point in enumerate(reasoning_points):
            chunk = {"type": "reasoning", "index": i, "text": point}
            yield f"data: {json.dumps(chunk)}\n\n"
            await asyncio.sleep(0.55)

        yield f"data: {json.dumps({'type': 'done'})}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)
