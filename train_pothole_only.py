"""
train_pothole_only.py
=====================
Trains YOLOv8m on pothole-only dataset.
Single class = much higher mAP50 expected (0.70 - 0.85+)
Run AFTER make_pothole_only.py
"""

from pathlib import Path
from ultralytics import YOLO

DATA_YAML = Path(__file__).parent / "pothole_only_dataset" / "data.yaml"

if not DATA_YAML.exists():
    print("ERROR: Run make_pothole_only.py first!")
    exit(1)

print("="*60)
print("  Training YOLOv8m - Pothole Only (1 class)")
print("="*60)

model = YOLO("yolov8m.pt")
model.train(
    data        = str(DATA_YAML),
    epochs      = 100,
    imgsz       = 640,
    batch       = 8,
    device      = 0,
    cos_lr      = True,
    mosaic      = 1.0,
    mixup       = 0.1,
    degrees     = 10.0,
    hsv_v       = 0.4,
    patience    = 25,
    amp         = True,
    verbose     = True,
    name        = "pothole_only_v8m",
    save_period = 10,
)

# Final validation
print("\nFinal validation with TTA...")
best = YOLO("runs/detect/pothole_only_v8m/weights/best.pt")
metrics = best.val(data=str(DATA_YAML), augment=True)
print(f"\n{'='*60}")
print(f"  mAP50    : {metrics.box.map50:.4f}")
print(f"  Precision: {metrics.box.mp:.4f}")
print(f"  Recall   : {metrics.box.mr:.4f}")
print(f"{'='*60}")
print("\nbest.pt -> runs/detect/pothole_only_v8m/weights/best.pt")
