"""Helpers shared by the training and evaluation scripts."""

from __future__ import annotations

import random
from pathlib import Path

import yaml

PROCESSED_DIR = Path("data/processed")


def runtime_data_yaml(fraction: float = 1.0, seed: int = 42) -> str:
    """Write runs/data.runtime.yaml with an absolute dataset path.

    Ultralytics resolves relative dataset paths against its own datasets folder,
    so we give it the absolute path of data/processed on *this* machine.

    With fraction < 1, train on a seeded random subset. (Ultralytics' own `fraction` keeps
    the first files in alphabetical order, i.e. almost only one image source of D-Fire.)
    """
    src = PROCESSED_DIR / "data.yaml"
    with open(src, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["path"] = str(PROCESSED_DIR.resolve())
    dst = Path("runs/data.runtime.yaml")  # outside the DVC-tracked folder
    dst.parent.mkdir(parents=True, exist_ok=True)
    if fraction < 1:
        images = sorted((PROCESSED_DIR / "train" / "images").iterdir())
        subset = random.Random(seed).sample(images, max(1, round(len(images) * fraction)))
        train_list = dst.with_name("train_subset.txt")
        lines = [str(p.resolve()) for p in sorted(subset)]
        train_list.write_text("\n".join(lines), encoding="utf-8")
        cfg["train"] = str(train_list.resolve())
    with open(dst, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return str(dst)


def load_params(section: str, path: str = "params.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)[section]
