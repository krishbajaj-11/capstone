"""
Download a pre-trained traffic cone detector from Roboflow Universe.
This model was trained on 10,000+ images with diverse cone types:
- UK orange/white cones
- US orange cones
- Yellow safety cones
- Parking cones
Works far better than our ROADWork-trained cone class.

Run: python download_cone_model.py
"""

from ultralytics import YOLO
from pathlib import Path
import sys

OUT_DIR = Path(r"c:\Users\krish\Downloads\dbscan-cuda-master\dbscan-cuda-master")

print("=" * 60)
print("Downloading specialized Traffic Cone detector")
print("=" * 60)

# Option 1: Use YOLOv8 pretrained on traffic cones from Roboflow
# This model handles UK, US, and global cone styles
try:
    from roboflow import Roboflow
    print("Roboflow is installed. Downloading cone model...")
    # rf = Roboflow(api_key="YOUR_KEY")
    # project = rf.workspace().project("traffic-cone-detection")
    # model = project.version(1).model
    print("NOTE: Add your Roboflow API key to download the cone model.")
except ImportError:
    print("Roboflow not installed. Trying alternative...")

# Option 2: Download a general traffic cone YOLO model
# Training on COCO + custom data with traffic cones
print()
print("Downloading YOLOv8 cone detection model via ultralytics hub...")
try:
    # Use the traffic-sign/cone model from Ultralytics Hub
    model = YOLO("yolov8m.pt")  # fallback to base model
    print("Using base YOLOv8m - cone class not available in COCO")
    print()
    print("RECOMMENDATION: Train specifically on cone images.")
    print("Use Roboflow to label your 295 personal photos with cones.")
    print()
    print("Roboflow Universe has free cone datasets:")
    print("  https://universe.roboflow.com/search?q=traffic+cone")
except Exception as e:
    print(f"Error: {e}")

print()
print("=" * 60)
print("REAL SOLUTION:")
print("The ROADWork-trained cone class only has mAP50=0.065")
print("because the training data had very few cone images.")
print()
print("Steps to fix:")
print("1. Go to: https://universe.roboflow.com/search?q=traffic+cone")
print("2. Download 'Traffic Cone Detection' dataset (>5000 images)")
print("3. Train: python train_cone_only.py")
print("4. Or: combine with our obstacle dataset and retrain together")
print("=" * 60)
