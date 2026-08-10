from __future__ import annotations

import math
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

from src.inference import detect_image, load_model

app = FastAPI(title="Road Hazard Detector API", version="1.2.0")

# Serve built React frontend
BASE_DIR       = Path(__file__).parent
FRONTEND_DIST  = BASE_DIR / "pothole-map" / "dist"

app.add_middleware(
    CORSMiddleware,
    # Allow any origin so a phone on the same LAN can reach this API.
    # For production, restrict this to your specific LAN IP / domain.
    allow_origins=["*"],
    allow_credentials=False,          # must be False when allow_origins="*"
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model instances (loaded once at startup)
model              = None
obstacle_model     = None
waterlogging_model = None

MODEL_PATH              = r"C:\Users\krish\runs\detect\pothole_v8m_final\weights\best.pt"
OBSTACLE_MODEL_PATH     = r"C:\Users\krish\Downloads\dbscan-cuda-master\dbscan-cuda-master\runs\obstacle\obstacle_v8m\weights\best.pt"
WATERLOGGING_MODEL_PATH = r"C:\Users\krish\Downloads\dbscan-cuda-master\dbscan-cuda-master\waterlogging.pt"

# Obstacle class names (from training)
OBSTACLE_CLASSES = {0: "cone", 1: "barrel", 2: "barrier"}

# ---------------------------------------------------------------------------
# Size estimation using a simple pinhole camera model
# ---------------------------------------------------------------------------
# Assumptions:
#   - Typical dashcam / phone camera mounted ~1.2 m above road surface
#   - Horizontal FOV ≈ 60° (common for dashcams / wide-angle phone cameras)
#   - Road is a flat ground plane
#   - Pothole y-position in image tells us approx distance from camera
#
# The closer the pothole appears (lower in image), the smaller the
# "real-world pixel size".  Further potholes look smaller in pixels but
# represent more real-world area.
# ---------------------------------------------------------------------------

CAMERA_HEIGHT_M = 1.2   # metres above road surface
HFOV_DEG        = 60.0  # horizontal field of view


def _distance_from_y(y_bottom_norm: float) -> float:
    """
    Estimate ground-plane distance (metres) from the normalised y-coordinate
    of the bottom edge of the bounding box.
    y_bottom_norm = 1.0  →  pothole very close (~1.5 m)
    y_bottom_norm = 0.5  →  pothole ~6 m away
    y_bottom_norm = 0.3  →  pothole ~15 m away
    """
    if y_bottom_norm >= 0.88:
        return 1.5
    if y_bottom_norm >= 0.75:
        return 2.5
    if y_bottom_norm >= 0.60:
        return 4.0
    if y_bottom_norm >= 0.45:
        return 7.0
    return 12.0


def estimate_pothole_size(
    bbox_xyxy: list[float],
    image_width: int,
    image_height: int,
    camera_height_m: float = CAMERA_HEIGHT_M,
    hfov_deg: float = HFOV_DEG,
    mm_per_pixel: float | None = None,
) -> dict:
    """
    Return estimated real-world size of a pothole bounding box.

    If mm_per_pixel is provided (from camera calibration), uses accurate
    pixel-to-mm conversion. Otherwise falls back to pinhole camera model.

    Returns a dict with:
        width_cm, height_cm, area_cm2,
        size_category ('Small' | 'Medium' | 'Large' | 'Critical'),
        severity       ('low' | 'moderate' | 'high' | 'critical'),
        estimated_distance_m, calibrated (bool)
    """
    x1, y1, x2, y2 = bbox_xyxy
    bbox_w_px = max(1.0, x2 - x1)
    bbox_h_px = max(1.0, y2 - y1)

    if mm_per_pixel and mm_per_pixel > 0:
        # ── Calibrated path (accurate) ────────────────────────────────────
        width_cm  = round(bbox_w_px * mm_per_pixel / 10, 1)
        height_cm = round(bbox_h_px * mm_per_pixel / 10, 1)
        area_cm2  = round(width_cm * height_cm, 1)
        distance_m = None
        calibrated = True
    else:
        # ── Fallback: pinhole camera model ───────────────────────────────
        y_bottom_norm = y2 / image_height
        distance_m = _distance_from_y(y_bottom_norm)

        half_hfov_rad  = math.radians(hfov_deg / 2)
        real_frame_w_m = 2.0 * distance_m * math.tan(half_hfov_rad)

        aspect = image_height / image_width
        vfov_deg = hfov_deg * aspect * 0.80
        half_vfov_rad  = math.radians(vfov_deg / 2)
        real_frame_h_m = 2.0 * distance_m * math.tan(half_vfov_rad)

        width_m   = (bbox_w_px / image_width)  * real_frame_w_m
        height_m  = (bbox_h_px / image_height) * real_frame_h_m
        width_cm  = round(width_m  * 100, 1)
        height_cm = round(height_m * 100, 1)
        area_cm2  = round(width_cm * height_cm, 1)
        calibrated = False

    # Severity classification by largest dimension
    max_dim = max(width_cm, height_cm)
    if max_dim < 15:
        size_category, severity = "Small",    "low"
    elif max_dim < 30:
        size_category, severity = "Medium",   "moderate"
    elif max_dim < 60:
        size_category, severity = "Large",    "high"
    else:
        size_category, severity = "Critical", "critical"

    return {
        "width_cm":             width_cm,
        "height_cm":            height_cm,
        "area_cm2":             area_cm2,
        "size_category":        size_category,
        "severity":             severity,
        "estimated_distance_m": round(distance_m, 1) if distance_m else None,
        "calibrated":           calibrated,
    }


# ---------------------------------------------------------------------------
# Calibration request model
# ---------------------------------------------------------------------------
class CalibrateRequest(BaseModel):
    # Four corner points clicked by user [TL, TR, BR, BL] in image pixel coords
    points: list[list[float]]   # [[x,y], [x,y], [x,y], [x,y]]
    real_width_mm: float        # real-world width of reference object in mm


# ---------------------------------------------------------------------------
# Startup
# ---------------------------------------------------------------------------

@app.on_event("startup")
async def load_model_on_startup():
    global model, obstacle_model, waterlogging_model
    from ultralytics import YOLO

    # ── 1. Waterlogging model (runs first) ───────────────────────────────────
    try:
        print(f"Loading waterlogging model from {WATERLOGGING_MODEL_PATH}...")
        waterlogging_model = YOLO(WATERLOGGING_MODEL_PATH)
        print("Waterlogging model loaded!")
    except Exception as e:
        print(f"WARNING: Waterlogging model not loaded: {e}")
        waterlogging_model = None

    # ── 2. Pothole model ──────────────────────────────────────────────────────
    print(f"Loading pothole model from {MODEL_PATH}...")
    model = load_model(MODEL_PATH, device_index=0, require_cuda=False)
    print("Pothole model loaded!")

    # ── 3. Obstacle model ─────────────────────────────────────────────────────
    try:
        print(f"Loading obstacle model from {OBSTACLE_MODEL_PATH}...")
        obstacle_model = YOLO(OBSTACLE_MODEL_PATH)
        print("Obstacle model loaded! Classes: cone, barrel, barrier")
    except Exception as e:
        print(f"WARNING: Obstacle model not loaded: {e}")
        obstacle_model = None


# ---------------------------------------------------------------------------
# Cross-model Non-Maximum Suppression
# ---------------------------------------------------------------------------

def _iou(a: list[float], b: list[float]) -> float:
    """Compute Intersection-over-Union for two [x1,y1,x2,y2] boxes."""
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)


def _containment(small: list[float], large: list[float]) -> float:
    """
    Fraction of 'small' box's area that is covered by 'large' box.
    Returns 1.0 if 'small' is fully inside 'large', 0.0 if no overlap.
    This works even when one box is much bigger than the other (IoU would
    be near zero in that case despite full containment).
    """
    ix1 = max(small[0], large[0])
    iy1 = max(small[1], large[1])
    ix2 = min(small[2], large[2])
    iy2 = min(small[3], large[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_small = max(1.0, (small[2] - small[0]) * (small[3] - small[1]))
    return inter / area_small


def apply_cross_model_nms(
    detections: list[dict],
    same_type_iou_thresh: float = 0.45,
    wl_vs_pothole_contain_thresh: float = 0.40,
) -> list[dict]:
    """
    Remove redundant overlapping boxes across all models:

    1. Same-type NMS: within each detection_type, keep only the
       highest-confidence box when two boxes overlap > same_type_iou_thresh.

    2. Cross-type priority (containment-based): a pothole box is suppressed
       when ≥ 40% of its area lies inside a waterlogging box.
       Uses containment ratio instead of IoU so that a small pothole box
       fully inside a large waterlogging box is always caught.
    """
    if not detections:
        return []

    # ── Step 1: same-type NMS ──────────────────────────────────────────────
    by_type: dict[str, list[dict]] = {}
    for d in detections:
        by_type.setdefault(d["detection_type"], []).append(d)

    kept: list[dict] = []
    for dtype, dets in by_type.items():
        # Sort descending by confidence
        dets = sorted(dets, key=lambda x: x.get("confidence", 0), reverse=True)
        suppressed = [False] * len(dets)
        for i in range(len(dets)):
            if suppressed[i]:
                continue
            kept.append(dets[i])
            for j in range(i + 1, len(dets)):
                if suppressed[j]:
                    continue
                if _iou(dets[i]["bbox_xyxy"], dets[j]["bbox_xyxy"]) > same_type_iou_thresh:
                    suppressed[j] = True

    # ── Step 2: waterlogging suppresses contained potholes ─────────────────
    # A pothole whose box is ≥ 40% covered by a waterlogging box is dropped.
    wl_boxes = [d for d in kept if d["detection_type"] == "waterlogging"]
    other_kept = []
    for d in kept:
        if d["detection_type"] != "pothole":
            other_kept.append(d)
            continue
        dominated = any(
            _containment(d["bbox_xyxy"], wl["bbox_xyxy"]) >= wl_vs_pothole_contain_thresh
            for wl in wl_boxes
        )
        if not dominated:
            other_kept.append(d)

    return other_kept


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    conf_threshold: float = 0.15,
    device_index: int = 0,
    mm_per_pixel: float = 0.0,
):
    try:
        contents = await file.read()
        image_pil = Image.open(BytesIO(contents))

        image_rgb = np.array(image_pil)
        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        img_h, img_w = image_bgr.shape[:2]

        calibrated_mpp = mm_per_pixel if mm_per_pixel > 0 else None
        enriched = []

        # ── 1. Waterlogging model (highest priority – runs first) ─────────
        if waterlogging_model is not None:
            try:
                wl_results = waterlogging_model(
                    image_bgr,
                    conf=max(conf_threshold * 0.8, 0.10),
                    verbose=False,
                )[0]
                if wl_results.boxes is not None:
                    for box in wl_results.boxes:
                        cls_id   = int(box.cls[0])
                        conf_val = float(box.conf[0])
                        xyxy     = box.xyxy[0].tolist()
                        x1, y1, x2, y2 = xyxy
                        # Severity based on area fraction of the image
                        area_frac = ((x2 - x1) * (y2 - y1)) / max(img_w * img_h, 1)
                        if area_frac < 0.05:
                            wl_severity, wl_category = "low",      "Minor"
                        elif area_frac < 0.15:
                            wl_severity, wl_category = "moderate", "Moderate"
                        elif area_frac < 0.30:
                            wl_severity, wl_category = "high",     "Severe"
                        else:
                            wl_severity, wl_category = "critical", "Critical"
                        # Try to get class name from model metadata
                        wl_names = wl_results.names or {}
                        wl_label = wl_names.get(cls_id, "waterlogging")
                        enriched.append({
                            "class_id":             cls_id,
                            "label":                wl_label,
                            "confidence":           round(conf_val, 3),
                            "bbox_xyxy":            [round(v, 1) for v in xyxy],
                            "detection_type":       "waterlogging",
                            "severity":             wl_severity,
                            "size_category":        wl_category,
                            "width_cm":             None,
                            "height_cm":            None,
                            "area_cm2":             None,
                            "estimated_distance_m": None,
                            "calibrated":           False,
                        })
            except Exception as wl_err:
                print(f"Waterlogging model error: {wl_err}")

        # ── 2. Pothole model ──────────────────────────────────────────────
        _, pothole_dets = detect_image(
            model, image_bgr,
            conf_threshold=conf_threshold,
            device_index=device_index,
        )
        for det in pothole_dets:
            size_info = estimate_pothole_size(
                det["bbox_xyxy"], img_w, img_h,
                mm_per_pixel=calibrated_mpp,
            )
            enriched.append({
                **det,
                **size_info,
                "detection_type": "pothole",
                "label": "pothole",
            })

        # ── 2. Obstacle model (cone / barrel / barrier) ───────────────────
        if obstacle_model is not None:
            try:
                obs_results = obstacle_model(
                    image_bgr,
                    conf=max(conf_threshold * 0.6, 0.10),  # lower = catch more obstacle types
                    verbose=False,
                )[0]
                if obs_results.boxes is not None:
                    for box in obs_results.boxes:
                        cls_id = int(box.cls[0])
                        conf   = float(box.conf[0])
                        xyxy   = box.xyxy[0].tolist()
                        obs_label = OBSTACLE_CLASSES.get(cls_id, "obstacle")
                        size_info = estimate_pothole_size(
                            xyxy, img_w, img_h,
                            mm_per_pixel=calibrated_mpp,
                        )
                        enriched.append({
                            "class_id":   cls_id,
                            "label":      obs_label,
                            "confidence": round(conf, 3),
                            "bbox_xyxy":  [round(v, 1) for v in xyxy],
                            "detection_type": "obstacle",
                            **size_info,
                        })
            except Exception as obs_err:
                print(f"Obstacle model error: {obs_err}")

        # ── Apply cross-model NMS to remove redundant overlapping boxes ──
        enriched = apply_cross_model_nms(
            enriched,
            same_type_iou_thresh=0.45,
            wl_vs_pothole_contain_thresh=0.40,
        )
        print(f"After NMS: {len(enriched)} detection(s) kept")

        num_wl  = sum(1 for d in enriched if d["detection_type"] == "waterlogging")
        num_ph  = sum(1 for d in enriched if d["detection_type"] == "pothole")
        num_obs = sum(1 for d in enriched if d["detection_type"] == "obstacle")
        return {
            "success":                True,
            "num_detections":         len(enriched),
            "num_waterlogging":       num_wl,
            "num_potholes":           num_ph,
            "num_obstacles":          num_obs,
            "image_width":            img_w,
            "image_height":           img_h,
            "detections":             enriched,
            "message":                f"Found {len(enriched)} detection(s): {num_wl} waterlogging, {num_ph} pothole(s), {num_obs} obstacle(s)",
        }

    except Exception as e:
        return {
            "success":        False,
            "num_detections": 0,
            "image_width":    0,
            "image_height":   0,
            "detections":     [],
            "message":        f"Error: {str(e)}",
        }



@app.post("/calibrate")
async def calibrate(payload: CalibrateRequest):
    """
    Compute mm_per_pixel from 4 user-clicked corners of a reference object.

    Body JSON:
      points: [[x,y],[x,y],[x,y],[x,y]]  # TL, TR, BR, BL in image pixels
      real_width_mm: float                # real width of object (e.g. 210 for A4)

    Returns:
      mm_per_pixel: float  — use this in future /predict calls
    """
    try:
        pts = payload.points
        if len(pts) != 4:
            return {"success": False, "error": "Exactly 4 points required [TL, TR, BR, BL]"}

        import math as _math
        tl, tr, br, bl = pts

        top_w    = _math.hypot(tr[0] - tl[0], tr[1] - tl[1])
        bottom_w = _math.hypot(br[0] - bl[0], br[1] - bl[1])
        avg_px_width = (top_w + bottom_w) / 2.0

        if avg_px_width <= 0:
            return {"success": False, "error": "Points too close together"}

        mm_per_pixel = payload.real_width_mm / avg_px_width

        return {
            "success":       True,
            "mm_per_pixel":  round(mm_per_pixel, 6),
            "avg_px_width":  round(avg_px_width, 2),
            "real_width_mm": payload.real_width_mm,
            "message":       f"Calibrated: {mm_per_pixel:.4f} mm/pixel",
        }

    except Exception as e:
        return {"success": False, "error": str(e)}


@app.get("/health")
async def health_check():
    return {
        "status":                     "healthy",
        "waterlogging_model_loaded":   waterlogging_model is not None,
        "pothole_model_loaded":        model is not None,
        "obstacle_model_loaded":       obstacle_model is not None,
        "waterlogging_model_path":     WATERLOGGING_MODEL_PATH,
        "pothole_model_path":          MODEL_PATH,
        "obstacle_model_path":         OBSTACLE_MODEL_PATH,
        "obstacle_classes":            OBSTACLE_CLASSES,
        "detection_order":             ["waterlogging", "pothole", "obstacle"],
    }


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def root():
    index = FRONTEND_DIST / "index.html"
    if index.exists():
        return HTMLResponse(content=index.read_text(encoding="utf-8"))
    return HTMLResponse(content="<h1>Pothole Detector API</h1><p>Frontend not found. Visit <a href='/docs'>/docs</a></p>")


# Mount static assets (JS/CSS) and serve index.html for all other routes
if FRONTEND_DIST.exists():
    app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIST / "assets")), name="assets")

    @app.get("/{full_path:path}", response_class=HTMLResponse, include_in_schema=False)
    async def serve_spa(full_path: str):
        index = FRONTEND_DIST / "index.html"
        return HTMLResponse(content=index.read_text(encoding="utf-8"))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
