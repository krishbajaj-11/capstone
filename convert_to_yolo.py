"""
Convert ROADWork Cityscapes segmentation masks -> YOLO bounding box format
Classes extracted: cone(17), barrel(18), barrier(19)
Remapped to YOLO:  cone=0,  barrel=1,   barrier=2
"""

import os
import sys
import numpy as np
from PIL import Image
from scipy import ndimage
from pathlib import Path
import shutil
from tqdm import tqdm

# Paths
BASE      = Path(r"c:\Users\krish\Downloads\dbscan-cuda-master\dbscan-cuda-master")
IMG_DIR   = BASE / "images" / "images"
ANN_TRAIN = BASE / "images" / "gtFine" / "train"
ANN_VAL   = BASE / "images" / "gtFine" / "val"
OUT_DIR   = BASE / "obstacle_dataset"

# Class mapping: ROADWork segmentation ID -> YOLO class index
TARGET_CLASSES = {
    17: 0,   # cone    -> 0
    18: 1,   # barrel  -> 1
    19: 2,   # barrier -> 2
}

MIN_BBOX_AREA = 400   # skip boxes smaller than ~20x20px (noise)


def mask_to_yolo_boxes(label_img_path, img_w, img_h):
    """
    Read a _labelIds.png segmentation mask.
    Extract bounding boxes for cone/barrel/barrier classes.
    Returns list of (class_idx, cx_norm, cy_norm, w_norm, h_norm)
    """
    arr = np.array(Image.open(label_img_path))
    boxes = []

    for seg_id, yolo_cls in TARGET_CLASSES.items():
        binary = (arr == seg_id).astype(np.uint8)
        if binary.sum() == 0:
            continue

        # Find individual object instances via connected components
        labeled, n_components = ndimage.label(binary)

        for comp_idx in range(1, n_components + 1):
            comp = (labeled == comp_idx)
            rows = np.any(comp, axis=1)
            cols = np.any(comp, axis=0)
            rmin, rmax = np.where(rows)[0][[0, -1]]
            cmin, cmax = np.where(cols)[0][[0, -1]]

            # Filter tiny detections (likely noise)
            area = (rmax - rmin) * (cmax - cmin)
            if area < MIN_BBOX_AREA:
                continue

            # Normalize to [0, 1] for YOLO format
            cx = (cmin + cmax) / 2.0 / img_w
            cy = (rmin + rmax) / 2.0 / img_h
            w  = (cmax - cmin) / img_w
            h  = (rmax - rmin) / img_h

            # Clamp to [0, 1]
            cx = max(0.0, min(1.0, cx))
            cy = max(0.0, min(1.0, cy))
            w  = max(0.0, min(1.0, w))
            h  = max(0.0, min(1.0, h))

            if w > 0 and h > 0:
                boxes.append((yolo_cls, cx, cy, w, h))

    return boxes


def process_split(ann_dir, split_name):
    """Process train or val split. Returns count of images with obstacles."""
    out_img = OUT_DIR / "images" / split_name
    out_lbl = OUT_DIR / "labels" / split_name
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)

    label_files = sorted([f for f in os.listdir(ann_dir) if f.endswith("_labelIds.png")])
    processed = 0
    skipped = 0
    no_box = 0

    for lf in tqdm(label_files, desc="Converting " + split_name):
        # Map annotation filename -> image filename
        stem = lf.replace("_labelIds.png", "")
        img_path = IMG_DIR / (stem + ".jpg")

        if not img_path.exists():
            skipped += 1
            continue

        try:
            img = Image.open(img_path)
            img_w, img_h = img.size
        except Exception:
            skipped += 1
            continue

        boxes = mask_to_yolo_boxes(ann_dir / lf, img_w, img_h)

        # Only keep images that have at least one obstacle
        if not boxes:
            no_box += 1
            continue

        # Copy image to output
        shutil.copy2(img_path, out_img / (stem + ".jpg"))

        # Write YOLO label file
        with open(out_lbl / (stem + ".txt"), "w") as f:
            for cls, cx, cy, w, h in boxes:
                f.write("%d %.6f %.6f %.6f %.6f\n" % (cls, cx, cy, w, h))

        processed += 1

    print("  %s: %d kept | %d no obstacle | %d missing image" % (
        split_name, processed, no_box, skipped))
    return processed


if __name__ == "__main__":
    print("=" * 60)
    print("ROADWork Segmentation -> YOLO Conversion")
    print("Classes: cone(0), barrel(1), barrier(2)")
    print("=" * 60)

    n_train = process_split(ANN_TRAIN, "train")
    n_val   = process_split(ANN_VAL,   "val")

    # Write data.yaml
    yaml_path = OUT_DIR / "obstacle_data.yaml"
    with open(yaml_path, "w") as f:
        f.write("# Obstacle Detection Dataset\n")
        f.write("# Converted from ROADWork segmentation masks\n\n")
        f.write("path: %s\n" % OUT_DIR.as_posix())
        f.write("train: images/train\n")
        f.write("val:   images/val\n\n")
        f.write("nc: 3\n")
        f.write("names:\n")
        f.write("  0: cone\n")
        f.write("  1: barrel\n")
        f.write("  2: barrier\n")

    print()
    print("=" * 60)
    print("DONE!")
    print("  Train images with obstacles : %d" % n_train)
    print("  Val   images with obstacles : %d" % n_val)
    print("  Dataset YAML : %s" % yaml_path)
    print("=" * 60)
    print("Next step: python train_obstacle.py")
