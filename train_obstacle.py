"""
Train YOLOv8m obstacle detector (cone, barrel, barrier)
Same architecture as existing pothole model -> easy to merge later
"""

from ultralytics import YOLO
from pathlib import Path

BASE    = Path(r"c:\Users\krish\Downloads\dbscan-cuda-master\dbscan-cuda-master")
YAML    = BASE / "obstacle_dataset" / "obstacle_data.yaml"
WEIGHTS = BASE / "yolov8m.pt"   # same base weights as pothole model

def main():
    print("=" * 60)
    print("Training YOLOv8m Obstacle Detector")
    print("Classes: cone(0), barrel(1), barrier(2)")
    print("=" * 60)

    print("Loading YOLOv8m base weights: %s" % WEIGHTS)
    model = YOLO(str(WEIGHTS))

    print("Starting training...")
    results = model.train(
        data         = str(YAML),
        epochs       = 60,
        imgsz        = 640,
        batch        = 8,        # safe for RTX 4050 6GB
        device       = 0,        # GPU
        workers      = 4,
        patience     = 15,       # early stop if no improvement for 15 epochs
        optimizer    = "AdamW",
        lr0          = 0.001,
        lrf          = 0.01,
        momentum     = 0.937,
        weight_decay = 0.0005,
        warmup_epochs= 3,
        # Augmentation (helps with small dataset)
        mosaic       = 1.0,
        flipud       = 0.1,
        fliplr       = 0.5,
        degrees      = 5.0,
        translate    = 0.1,
        scale        = 0.4,
        hsv_h        = 0.015,
        hsv_s        = 0.7,
        hsv_v        = 0.4,
        project      = str(BASE / "runs" / "obstacle"),
        name         = "obstacle_v8m",
        exist_ok     = True,
        verbose      = True,
    )

    print()
    print("=" * 60)
    print("Training complete!")
    best = BASE / "runs" / "obstacle" / "obstacle_v8m" / "weights" / "best.pt"
    print("Best model: %s" % best)
    print("Classes: 0=cone  1=barrel  2=barrier")
    print("=" * 60)
    print("Next: update api.py to load both pothole + obstacle models")

if __name__ == "__main__":
    main()
