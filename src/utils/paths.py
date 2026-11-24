"""Helpers shared by the training and evaluation scripts."""

from __future__ import annotations

from pathlib import Path

import yaml

PROCESSED_DIR = Path("data/processed")


def runtime_data_yaml() -> str:
    """Write runs/data.runtime.yaml with an absolute dataset path.

    Ultralytics resolves relative dataset paths against its own datasets folder,
    so we give it the absolute path of data/processed on *this* machine.
    """
    src = PROCESSED_DIR / "data.yaml"
    with open(src, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["path"] = str(PROCESSED_DIR.resolve())
    dst = Path("runs/data.runtime.yaml")  # outside the DVC-tracked folder
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return str(dst)


def load_params(section: str, path: str = "params.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)[section]
