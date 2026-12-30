"""Tests of the data, threshold and ablation logic (no training, no dataset needed)."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from src.data import prepare
from src.models.metrics import alert_metrics, alert_rate, choose_threshold
from src.utils import paths


def test_alert_rate():
    assert alert_rate(np.array([0.1, 0.5, 0.9]), 0.5) == pytest.approx(2 / 3)
    assert alert_rate(np.array([]), 0.5) == 0.0


def test_threshold_is_the_lowest_that_respects_the_limit():
    negatives = np.linspace(0, 0.8, 100)
    threshold = choose_threshold(negatives, 0.05)
    assert alert_rate(negatives, threshold) <= 0.05
    assert alert_rate(negatives, threshold - 0.01) > 0.05


def test_alert_metrics_per_group():
    scores = {
        "negative": np.array([0.1, 0.6]),
        "positive": np.array([0.7, 0.8]),
        "smoke": np.array([0.2, 0.8]),
        "fire": np.array([0.7]),
    }
    assert alert_metrics(scores, 0.5) == {
        "false_alarm_rate": 0.5,
        "fire_event_detection_rate": 1.0,
        "smoke_image_recall": 0.5,
        "fire_image_recall": 1.0,
    }


def make_images(folder: Path, names: list[str]) -> None:
    folder.mkdir(parents=True)
    for name in names:
        (folder / name).write_bytes(b"")


def test_training_subset_is_seeded_and_mixes_sources(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    names = [f"{src}{i:03d}.jpg" for src in ("AoF", "WEB") for i in range(50)]
    make_images(tmp_path / "data/processed/train/images", names)
    (tmp_path / "data/processed/data.yaml").write_text("path: .\ntrain: train/images\n")

    def subset() -> list[str]:
        cfg = yaml.safe_load(Path(paths.runtime_data_yaml(0.4, seed=1)).read_text())
        return Path(cfg["train"]).read_text().splitlines()

    first = subset()
    assert len(first) == 40
    assert first == subset()
    assert {Path(p).name[:3] for p in first} == {"AoF", "WEB"}
    full = yaml.safe_load(Path(paths.runtime_data_yaml()).read_text())
    assert full["train"] == "train/images"


def test_prepare_never_mixes_test_images(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "params.yaml").write_text("prepare: {val_ratio: 0.2, seed: 42}")
    for split, count in {"train": 16, "val": 4, "test": 5}.items():
        make_images(
            tmp_path / f"data/raw/{split}/images", [f"{split}{i}.jpg" for i in range(count)]
        )
    prepare.main()
    found = {
        s: {p.name for p in (tmp_path / f"data/processed/{s}/images").iterdir()}
        for s in ("train", "val", "test")
    }
    assert {s: len(v) for s, v in found.items()} == {"train": 16, "val": 4, "test": 5}
    assert all(name.startswith("test") for name in found["test"])
    assert not found["train"] & found["val"]


def test_ablation_runs_are_valid():
    pytest.importorskip("ultralytics")
    pytest.importorskip("mlflow")
    from src.models.ablation import build_runs

    params = yaml.safe_load((Path(__file__).parents[1] / "params.yaml").read_text("utf-8"))
    runs = build_runs(params["train"], params["ablation"])
    reference = runs["yolo11s"]
    for name in ("yolo11s-scratch", "yolo11s-frozen", "yolo11s-no-mosaic", "yolo11s-320"):
        assert sum(runs[name][k] != reference[k] for k in reference) == 1
    with pytest.raises(SystemExit):
        build_runs(params["train"], {"base": {}, "runs": {"typo": {"mosaics": 0}}})


def test_promotion_gate_refuses_any_regression():
    pytest.importorskip("prefect")
    pytest.importorskip("ultralytics")
    from src.flows.retrain import is_promotable

    production = {"mAP50": 0.75, "smoke_image_recall": 0.95, "false_alarm_rate": 0.04}

    def gate(**changes) -> bool:
        return is_promotable({**production, **changes}, production, 0.0, 0.05)

    assert gate(mAP50=0.76)
    assert not gate(mAP50=0.80, smoke_image_recall=0.90)
    assert not gate(mAP50=0.80, smoke_image_recall=1.0, false_alarm_rate=1.0)


def test_drift_scenarios_keep_the_image_size():
    from PIL import Image

    from src.monitoring.simulate import SCENARIOS

    image = Image.new("RGB", (64, 48), (120, 130, 140))
    for transform in SCENARIOS.values():
        assert transform(image).size == image.size
    assert SCENARIOS["night"](image).getpixel((0, 0)) < image.getpixel((0, 0))
