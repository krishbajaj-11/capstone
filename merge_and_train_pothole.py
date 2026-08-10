# -*- coding: utf-8 -*-
"""
merge_and_train_pothole.py
==========================
1. Filters dataset1  -> pothole class only (class 3 -> remapped to 0)
2. Copies  dataset2  -> already pothole only (class 0)
3. Merges both into  combined_pothole/
4. Trains YOLOv8m   -> single class pothole detection

Expected mAP50: 0.70 - 0.88
Run: python merge_and_train_pothole.py
"""

import shutil
from pathlib import Path
from ultralytics import YOLO

BASE     = Path(__file__).parent
DS1      = BASE / "dataset1"
DS2      = BASE / "dataset2"
OUT      = BASE / "combined_pothole"

# dataset1 pothole class index
DS1_POTHOLE_ID = 3

# ─── STEP 1: Build combined_pothole/ ──────────────────────────────────────────

def copy_ds2(src_split, dst_split):
    """dataset2 is already pothole-only (class 0) — just copy."""
    img_src = DS2 / src_split / "images"
    lbl_src = DS2 / src_split / "labels"
    img_dst = OUT / dst_split / "images"
    lbl_dst = OUT / dst_split / "labels"
    img_dst.mkdir(parents=True, exist_ok=True)
    lbl_dst.mkdir(parents=True, exist_ok=True)

    count = 0
    if img_src.exists():
        for img in img_src.glob("*.*"):
            shutil.copy2(img, img_dst / ("ds2_" + img.name))
            count += 1
    if lbl_src.exists():
        for lbl in lbl_src.glob("*.txt"):
            shutil.copy2(lbl, lbl_dst / ("ds2_" + lbl.name))
    print(f"  dataset2/{src_split}: {count} images copied")
    return count


def filter_ds1(src_split, dst_split):
    """Filter dataset1 -> keep only pothole (class 3), remap to 0."""
    img_src = DS1 / src_split / "images"
    lbl_src = DS1 / src_split / "labels"
    img_dst = OUT / dst_split / "images"
    lbl_dst = OUT / dst_split / "labels"
    img_dst.mkdir(parents=True, exist_ok=True)
    lbl_dst.mkdir(parents=True, exist_ok=True)

    kept = skipped = 0
    for lbl_file in lbl_src.glob("*.txt"):
        lines = lbl_file.read_text().strip().splitlines()
        pothole_lines = []
        for line in lines:
            parts = line.strip().split()
            if parts and int(parts[0]) == DS1_POTHOLE_ID:
                parts[0] = "0"
                pothole_lines.append(" ".join(parts))

        if not pothole_lines:
            skipped += 1
            continue

        img_file = None
        for ext in [".jpg", ".jpeg", ".png"]:
            c = img_src / (lbl_file.stem + ext)
            if c.exists():
                img_file = c
                break
        if not img_file:
            skipped += 1
            continue

        shutil.copy2(img_file, img_dst / ("ds1_" + img_file.name))
        (lbl_dst / ("ds1_" + lbl_file.name)).write_text("\n".join(pothole_lines))
        kept += 1

    print(f"  dataset1/{src_split}: {kept} pothole images kept, {skipped} skipped")
    return kept


def build_dataset():
    if OUT.exists():
        print("Removing old combined_pothole/ ...")
        shutil.rmtree(OUT)

    print("\n[1/3] Copying dataset2 (already pothole-only) ...")
    n_train  = copy_ds2("train", "train")
    n_val    = copy_ds2("valid", "val")

    # dataset2 test -> val
    copy_ds2("test", "val")

    print("\n[2/3] Filtering dataset1 (pothole class only) ...")
    n_train += filter_ds1("train", "train")
    n_val   += filter_ds1("valid", "val")

    print("\n[3/3] Writing data.yaml ...")
    yaml = f"""\
# Combined pothole-only dataset
# dataset1 (pothole class filtered) + dataset2 (pothole only)
# Train: {n_train} images  |  Val: {n_val} images

train: {(OUT / 'train' / 'images').as_posix()}
val:   {(OUT / 'val'   / 'images').as_posix()}

nc: 1
names:
  - pothole
"""
    (OUT / "data.yaml").write_text(yaml)
    print(f"  Train: {n_train} images")
    print(f"  Val  : {n_val} images")
    print(f"  Saved -> combined_pothole/data.yaml")
    return n_train, n_val


# ─── STEP 2: Train ───────────────────────────────────────────────────────────

def train():
    data_yaml = OUT / "data.yaml"
    print(f"\n{'='*60}")
    print("  Training YOLOv8m - Pothole Only")
    print(f"{'='*60}\n")

    model = YOLO("yolov8m.pt")
    model.train(
        data        = str(data_yaml),
        epochs      = 100,
        imgsz       = 640,
        batch       = 8,
        device      = 0,
        cos_lr      = True,
        mosaic      = 1.0,
        mixup       = 0.15,
        degrees     = 10.0,
        hsv_v       = 0.4,
        hsv_s       = 0.7,
        fliplr      = 0.5,
        patience    = 20,
        amp         = True,
        verbose     = True,
        name        = "pothole_v8m_final",
        save_period = 10,
    )

    print("\nRunning final validation ...")
    best = YOLO("runs/detect/pothole_v8m_final/weights/best.pt")
    metrics = best.val(data=str(data_yaml), augment=True)

    print(f"\n{'='*60}")
    print(f"  FINAL RESULTS")
    print(f"  mAP50      : {metrics.box.map50:.4f}")
    print(f"  mAP50-95   : {metrics.box.map:.4f}")
    print(f"  Precision  : {metrics.box.mp:.4f}")
    print(f"  Recall     : {metrics.box.mr:.4f}")
    print(f"{'='*60}")
    print("\n  best.pt -> runs/detect/pothole_v8m_final/weights/best.pt")


# ─── MAIN ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("="*60)
    print("  Pothole-Only Dataset Merge + YOLOv8m Training")
    print("="*60)
    build_dataset()
    train()
