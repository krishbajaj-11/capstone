from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

# Import torch and YOLO lazily inside functions to avoid Streamlit's
# module-watcher accessing torch internals at import time.


def load_model(weights_path: str, device_index: int = 0, require_cuda: bool = True):
    import torch
    from ultralytics import YOLO

    if require_cuda and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available. This demo enforces GPU-only inference."
        )

    if torch.cuda.is_available():
        total = torch.cuda.device_count()
        if device_index < 0 or device_index >= total:
            raise ValueError(
                f"Requested CUDA device {device_index}, available range is 0..{total - 1}."
            )

    weights = Path(weights_path)
    if not weights.exists():
        raise FileNotFoundError(f"Weights file not found: {weights}")

    return YOLO(str(weights))


def detect_image(
    model,
    image_bgr: np.ndarray,
    conf_threshold: float = 0.25,
    device_index: int = 0,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    import torch

    device = str(device_index) if torch.cuda.is_available() else "cpu"

    result = model.predict(
        source=image_bgr,
        conf=conf_threshold,
        device=device,
        verbose=False,
    )[0]

    plotted_bgr = result.plot()
    plotted_rgb = cv2.cvtColor(plotted_bgr, cv2.COLOR_BGR2RGB)

    detections: list[dict[str, Any]] = []
    names = result.names

    if result.boxes is not None:
        for box in result.boxes:
            cls_idx = int(box.cls.item())
            confidence = float(box.conf.item())
            xyxy = box.xyxy[0].tolist()

            if isinstance(names, dict):
                label = str(names.get(cls_idx, cls_idx))
            else:
                label = str(names[cls_idx])

            detections.append(
                {
                    "class_id": cls_idx,
                    "label": label,
                    "confidence": confidence,
                    "bbox_xyxy": [float(v) for v in xyxy],
                }
            )

    return plotted_rgb, detections
