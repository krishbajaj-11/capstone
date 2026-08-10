"""
make_pothole_only.py
====================
Filters dataset1 to keep ONLY pothole class (class 3).
All other classes (alligator cracking=0, lateral=1, longitudinal=2) are removed.
Images with zero pothole annotations are also removed (clean dataset).

Output: pothole_only_dataset/
  train/images/  train/labels/
  val/images/    val/labels/
  data.yaml
"""

import shutil
from pathlib import Path

BASE    = Path(__file__).parent
DS1     = BASE / "dataset1"
OUT     = BASE / "pothole_only_dataset"

POTHOLE_CLASS_ID = 3   # class index in dataset1

def filter_split(src_split, dst_split):
    img_src = DS1 / src_split / "images"
    lbl_src = DS1 / src_split / "labels"
    img_dst = OUT / dst_split / "images"
    lbl_dst = OUT / dst_split / "labels"
    img_dst.mkdir(parents=True, exist_ok=True)
    lbl_dst.mkdir(parents=True, exist_ok=True)

    kept = removed = 0

    for lbl_file in lbl_src.glob("*.txt"):
        lines = lbl_file.read_text().strip().splitlines()

        # Keep only pothole lines, remap class id to 0
        pothole_lines = []
        for line in lines:
            parts = line.strip().split()
            if not parts:
                continue
            if int(parts[0]) == POTHOLE_CLASS_ID:
                parts[0] = "0"          # remap to class 0 (single class)
                pothole_lines.append(" ".join(parts))

        if not pothole_lines:
            removed += 1
            continue   # skip images with no potholes

        # Find corresponding image
        img_file = None
        for ext in [".jpg", ".jpeg", ".png"]:
            candidate = img_src / (lbl_file.stem + ext)
            if candidate.exists():
                img_file = candidate
                break

        if img_file is None:
            removed += 1
            continue

        # Copy image + write filtered label
        shutil.copy2(img_file, img_dst / img_file.name)
        (lbl_dst / lbl_file.name).write_text("\n".join(pothole_lines))
        kept += 1

    print(f"  {src_split}: kept {kept} images with potholes, removed {removed}")
    return kept


if __name__ == "__main__":
    if OUT.exists():
        shutil.rmtree(OUT)

    print("Filtering dataset1 -> pothole only...\n")
    n_train = filter_split("train", "train")
    n_val   = filter_split("valid", "val")

    # Write data.yaml
    yaml = f"""\
# Pothole-only dataset (filtered from dataset1)
# Train: {n_train} images
# Val:   {n_val} images

train: {(OUT / 'train' / 'images').as_posix()}
val:   {(OUT / 'val'   / 'images').as_posix()}

nc: 1
names:
  - pothole
"""
    (OUT / "data.yaml").write_text(yaml)

    print(f"\nDone!")
    print(f"  Train: {n_train} pothole images")
    print(f"  Val:   {n_val} pothole images")
    print(f"  Saved -> pothole_only_dataset/data.yaml")
    print(f"\nTo train after current run finishes:")
    print(f"  python train_pothole_only.py")
