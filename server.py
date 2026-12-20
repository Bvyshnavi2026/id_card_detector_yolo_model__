"""
ID Card Detection — FastAPI Backend
====================================
Routes:
  GET  /              → serves index.html
  POST /detect        → upload image bytes → returns JSON + annotated JPEG (base64)
  POST /camera/reset  → reset 3-frame temporal stabilizer for a camera session
  GET  /health        → model status check
  GET  /samples       → list sample images
  POST /detect/sample → detect on a named sample image
"""

import base64
import time
from pathlib import Path
from typing import Dict

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from ultralytics import YOLO

from id_card_pipeline import (
    DEFAULT_BLUR_THRESH,
    DEFAULT_CARD_CONF,
    DEFAULT_CONFIRM_FRAMES,
    DEFAULT_MIN_REL_H,
    DEFAULT_NMS_IOU,
    DEFAULT_PERSON_CONF,
    MIN_CONF_FOR_WEARING,
    StatusStabilizer,
    run_id_detection,
)

# ─────────────────────────────────────────────────────────────────────────────
# App setup
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR        = Path(__file__).parent
STATIC_DIR      = BASE_DIR / "static"
SAMPLE_DIR      = BASE_DIR / "sample_media"
PERSON_MODEL_PT = str(BASE_DIR / "yolo11n.pt")
CARD_MODEL_PT   = str(BASE_DIR / "runs/detect/id_card_training/weights/best.pt")

app = FastAPI(title="ID Card Detection API", version="3.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# Per-session 3-frame temporal stabilizers for live camera mode
_stabilizers: Dict[str, StatusStabilizer] = {}


def _get_stabilizer(session_id: str) -> StatusStabilizer:
    key = (session_id or "default")[:64]
    if key not in _stabilizers:
        _stabilizers[key] = StatusStabilizer(confirm_frames=DEFAULT_CONFIRM_FRAMES)
    return _stabilizers[key]


# ─────────────────────────────────────────────────────────────────────────────
# Model — loaded once at startup
# ─────────────────────────────────────────────────────────────────────────────
print("Loading YOLO models…")
person_model = YOLO(PERSON_MODEL_PT)
card_model   = YOLO(CARD_MODEL_PT) if Path(CARD_MODEL_PT).exists() else None
print(f"  Person model   : {PERSON_MODEL_PT}")
print(f"  Card model     : {CARD_MODEL_PT if card_model else 'NOT FOUND — card detection disabled'}")
print(f"  Min card conf  : {DEFAULT_CARD_CONF:.2f} (hard floor {MIN_CONF_FOR_WEARING:.2f})")
print(f"  NMS IoU        : {DEFAULT_NMS_IOU:.2f}")
print(f"  Confirm frames : {DEFAULT_CONFIRM_FRAMES}")


# ─────────────────────────────────────────────────────────────────────────────
# Detection wrapper
# ─────────────────────────────────────────────────────────────────────────────
def run_detection(
    img_bgr: np.ndarray,
    person_conf: float = DEFAULT_PERSON_CONF,
    card_conf:   float = DEFAULT_CARD_CONF,
    blur_thresh: float = DEFAULT_BLUR_THRESH,
    min_rel_h:   float = DEFAULT_MIN_REL_H,
    stabilize:   bool  = False,
    session_id:  str   = "default",
) -> dict:
    stabilizer = _get_stabilizer(session_id) if stabilize else None
    annotated, stats = run_id_detection(
        img_bgr=img_bgr,
        person_model=person_model,
        card_model=card_model,
        person_conf=person_conf,
        card_conf=card_conf,
        blur_thresh=blur_thresh,
        min_rel_h=min_rel_h,
        nms_iou=DEFAULT_NMS_IOU,
        stabilizer=stabilizer,
    )

    ok, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 92])
    b64 = base64.b64encode(buf.tobytes()).decode() if ok else ""

    # Strip raw float boxes from JSON payload for clean API responses
    people_json = []
    for p in stats["people"]:
        item = {k: v for k, v in p.items() if k != "box"}
        people_json.append(item)

    return {
        "image_b64":     b64,
        "width":         stats["width"],
        "height":        stats["height"],
        "total_people":  stats["total_people"],
        "total_cards":   stats["total_cards"],
        "detected":      stats["detected"],
        "no_card":       stats["no_card"],
        "uncertain":     stats["uncertain"],
        "unassociated":  stats["unassociated"],
        "people":        people_json,
        "card_model_ok": stats["card_model_ok"],
        "min_wearing_conf": MIN_CONF_FOR_WEARING,
        "stabilized":    stabilize,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
async def index():
    html_path = STATIC_DIR / "index.html"
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


@app.get("/health")
async def health():
    return {
        "status":           "ok",
        "card_model":       card_model is not None,
        "card_path":        CARD_MODEL_PT,
        "person_model":     PERSON_MODEL_PT,
        "default_card_conf": DEFAULT_CARD_CONF,
        "min_wearing_conf": MIN_CONF_FOR_WEARING,
        "confirm_frames":   DEFAULT_CONFIRM_FRAMES,
    }


@app.get("/samples")
async def list_samples():
    if not SAMPLE_DIR.exists():
        return {"samples": []}
    exts  = {".jpg", ".jpeg", ".png"}
    names = [f.name for f in sorted(SAMPLE_DIR.iterdir()) if f.suffix.lower() in exts]
    return {"samples": names}


@app.post("/camera/reset")
async def reset_camera(session_id: str = Form("default")):
    key = (session_id or "default")[:64]
    if key in _stabilizers:
        _stabilizers[key].reset()
    return {"status": "ok", "session_id": key}


@app.post("/detect")
async def detect_upload(
    file:        UploadFile = File(...),
    person_conf: float = Form(DEFAULT_PERSON_CONF),
    card_conf:   float = Form(DEFAULT_CARD_CONF),
    blur_thresh: float = Form(DEFAULT_BLUR_THRESH),
    min_rel_h:   float = Form(DEFAULT_MIN_REL_H),
    stabilize:   bool  = Form(False),
    session_id:  str   = Form("default"),
):
    data = await file.read()
    arr  = np.frombuffer(data, np.uint8)
    img  = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "Cannot decode image")

    t0     = time.perf_counter()
    result = run_detection(
        img, person_conf, card_conf, blur_thresh, min_rel_h,
        stabilize=stabilize, session_id=session_id,
    )
    result["elapsed_ms"] = round((time.perf_counter() - t0) * 1000)
    return JSONResponse(result)


@app.post("/detect/sample")
async def detect_sample(
    name:        str   = Form(...),
    person_conf: float = Form(DEFAULT_PERSON_CONF),
    card_conf:   float = Form(DEFAULT_CARD_CONF),
    blur_thresh: float = Form(DEFAULT_BLUR_THRESH),
    min_rel_h:   float = Form(DEFAULT_MIN_REL_H),
):
    path = SAMPLE_DIR / name
    if not path.exists():
        raise HTTPException(404, f"Sample '{name}' not found")
    img = cv2.imread(str(path))
    if img is None:
        raise HTTPException(400, "Cannot read sample image")

    t0     = time.perf_counter()
    result = run_detection(img, person_conf, card_conf, blur_thresh, min_rel_h, stabilize=False)
    result["elapsed_ms"] = round((time.perf_counter() - t0) * 1000)
    return JSONResponse(result)


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=False)
