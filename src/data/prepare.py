"""Prepare the D-Fire dataset for YOLO training.

Reads data/raw (official D-Fire train/test splits), carves a validation set out of
the official TRAIN split only, and writes data/processed/{train,val,test}/{images,labels}
plus the data.yaml file expected by Ultralytics.

Anti data-leakage rules:
  * the official TEST split is never touched (no resampling, no augmentation);
  * the validation set is drawn from TRAIN only, with a fixed seed;
  * no normalisation or augmentation happens here: YOLO applies augmentation
    on the fly during training, on the training images only.

Files are hard-linked when possible (no extra disk space), copied otherwise.
"""

from __future__ import annotations

import json
import os
import random
import shutil
from collections import Counter
from pathlib import Path

import yaml

RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/processed")
STATS_FILE = Path("reports/data_stats.json")
CLASS_NAMES = {0: "smoke", 1: "fire"}
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_params(path: str = "params.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)["prepare"]


def find_split_images(raw_dir: Path, split: str) -> list[Path]:
    """Return all images whose path contains a folder named `split` (train/test)."""
    images = [
        p
        for p in raw_dir.rglob("*")
        if p.suffix.lower() in IMG_EXTS and split in {part.lower() for part in p.parts}
    ]
    return sorted(images)


def label_for(image_path: Path) -> Path:
    """D-Fire layout: .../images/x.jpg  <->  .../labels/x.txt"""
    parts = list(image_path.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            break
    return Path(*parts).with_suffix(".txt")


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def write_split(name: str, images: list[Path], stats: dict) -> None:
    boxes: Counter = Counter()
    negatives = 0
    for img in images:
        link_or_copy(img, OUT_DIR / name / "images" / img.name)
        lbl = label_for(img)
        dst_lbl = OUT_DIR / name / "labels" / f"{img.stem}.txt"
        if lbl.exists() and lbl.stat().st_size > 0:
            link_or_copy(lbl, dst_lbl)
            for line in lbl.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    boxes[CLASS_NAMES.get(int(line.split()[0]), "unknown")] += 1
        else:
            negatives += 1  # no label file = scene without fire or smoke
    stats[name] = {
        "images": len(images),
        "negative_images": negatives,
        "boxes": dict(boxes),
    }


def main() -> None:
    params = load_params()
    # Some D-Fire copies (e.g. Kaggle) already split the official train set into train + val:
    # merge both, then carve our own seeded validation set.
    train_imgs = sorted(
        find_split_images(RAW_DIR, "train") + find_split_images(RAW_DIR, "val"),
        key=lambda p: p.name,
    )
    test_imgs = find_split_images(RAW_DIR, "test")
    if not train_imgs or not test_imgs:
        raise SystemExit(
            f"No images found under {RAW_DIR}/train or {RAW_DIR}/test. "
            "Download D-Fire and unzip it into data/raw first."
        )

    rng = random.Random(params["seed"])
    shuffled = train_imgs[:]
    rng.shuffle(shuffled)
    n_val = max(1, int(len(shuffled) * params["val_ratio"]))
    val_imgs, train_imgs = sorted(shuffled[:n_val]), sorted(shuffled[n_val:])

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)

    stats: dict = {}
    write_split("train", train_imgs, stats)
    write_split("val", val_imgs, stats)
    write_split("test", test_imgs, stats)

    data_yaml = {
        # Absolute path is rewritten at runtime by src/utils/paths.py, so the
        # DVC-cached folder stays portable between machines.
        "path": ".",
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "names": CLASS_NAMES,
    }
    with open(OUT_DIR / "data.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(data_yaml, f, sort_keys=False)

    STATS_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATS_FILE.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
