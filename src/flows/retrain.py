"""Prefect flow: drift check -> data -> train -> evaluate -> register -> promote if better.

Usage:
    python -m src.flows.retrain                 # retrains only if the API reports drift
    python -m src.flows.retrain --smoke-test    # same steps, tiny training (CPU laptop)
    python -m src.flows.retrain --force         # retrain even without drift
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import httpx
import mlflow
import numpy as np
import onnx
from PIL import Image
from prefect import flow, get_run_logger, task
from ultralytics import YOLO

from src.models.metrics import alert_metrics, choose_threshold
from src.models.registry import REGISTERED_NAME, set_status
from src.models.train import DEFAULT_TRACKING_URI, train_run
from src.utils.paths import PROCESSED_DIR, load_params, runtime_data_yaml

sys.path.insert(0, str(Path(__file__).parents[2] / "backend"))
from app.inference import FireDetector  # noqa: E402

API_URL = os.getenv("API_URL", "http://localhost:8000")
PRODUCTION_DIR = Path("models/production")
CANDIDATE_DIR = Path("models/candidate")
GATE_METRICS = ("mAP50", "smoke_image_recall")


def is_promotable(
    candidate: dict, production: dict, max_regression: float, max_false_alarm_rate: float
) -> bool:
    """No key metric gets worse, and false alarms respect the limit.

    Without the second rule, a model that raises an alert on every image has a perfect recall.
    """
    if candidate["false_alarm_rate"] > max_false_alarm_rate:
        return False
    return all(candidate[m] >= production[m] - max_regression for m in GATE_METRICS)


@task(retries=2, retry_delay_seconds=5)
def check_drift() -> dict:
    report = httpx.get(f"{API_URL}/drift", timeout=30).raise_for_status().json()
    get_run_logger().info(
        "drift_share=%s (limit %s)", report["drift_share"], report["drift_share_threshold"]
    )
    return report


@task(retries=1)
def pull_data() -> None:
    """Fetch the data version recorded in data/raw.dvc."""
    subprocess.run([sys.executable, "-m", "dvc", "pull", "data/raw.dvc"], check=True)


@task
def train(smoke_test: bool) -> tuple[str, dict, dict]:
    config = load_params("retrain")
    params = {**load_params("train"), **config["overrides"]}
    if smoke_test:
        params.update(config["smoke_test"])
    name = f"retrain-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}"
    tags = {"trigger": "drift", "smoke_test": str(smoke_test)}
    best, report = train_run(params, name, tags=tags)
    return str(best), report, params


@task
def export_onnx(best: str, params: dict) -> str:
    exported = YOLO(best).export(format="onnx", imgsz=params["imgsz"], simplify=False, opset=17)
    CANDIDATE_DIR.mkdir(parents=True, exist_ok=True)
    return str(shutil.move(exported, CANDIDATE_DIR / "best.onnx"))


@task
def evaluate(onnx_path: str, threshold: float | None = None) -> dict:
    """Scores on VAL. Without a threshold, choose it as in evaluate.py."""
    detector = FireDetector(onnx_path)
    detector.class_names = {0: "smoke", 1: "fire"}
    groups: dict[str, list[float]] = {"negative": [], "positive": [], "smoke": [], "fire": []}
    for path in sorted((PROCESSED_DIR / "val" / "images").iterdir()):
        label = PROCESSED_DIR / "val" / "labels" / f"{path.stem}.txt"
        lines = label.read_text(encoding="utf-8").splitlines() if label.exists() else []
        present = {detector.class_names[int(x.split()[0])] for x in lines if x.strip()}
        best = {"smoke": 0.0, "fire": 0.0}
        for det in detector.predict(Image.open(path), conf=0.01)[0]:
            name = detector.class_names[det.class_id]
            best[name] = max(best[name], det.confidence)
        groups["positive" if present else "negative"].append(max(best.values()))
        for name in present:
            groups[name].append(best[name])
    scores = {k: np.array(v) for k, v in groups.items()}
    if threshold is None:
        limit = load_params("evaluate")["max_false_alarm_rate"]
        threshold = choose_threshold(scores["negative"], limit)
    result = YOLO(onnx_path, task="detect").val(
        data=runtime_data_yaml(),
        split="val",
        imgsz=detector.input_size,
        batch=1,
        device="cpu",
        plots=False,
        verbose=False,
        project=str(Path("runs").resolve()),
        name="gate",
        exist_ok=True,
    )
    return {
        "mAP50": float(result.box.map50),
        "mAP50-95": float(result.box.map),
        "conf_threshold": threshold,
        **alert_metrics(scores, threshold),
    }


@task
def register(run_id: str, onnx_path: str, scores: dict) -> str:
    """New version in the Model Registry, always in Staging first."""
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics({f"gate_{k}": v for k, v in scores.items()})
        info = mlflow.onnx.log_model(
            onnx.load(onnx_path), name="onnx-model", registered_model_name=REGISTERED_NAME
        )
    version = str(info.registered_model_version)
    set_status(version, "Staging")
    return version


@task
def promote(version: str, onnx_path: str, report: dict, params: dict, scores: dict) -> None:
    set_status(version, "Production")
    metadata = {
        "name": REGISTERED_NAME,
        "architecture": params["model"].replace(".pt", ""),
        "version": report["run_id"][:8],
        "classes": {"0": "smoke", "1": "fire"},
        "input_size": params["imgsz"],
        "conf_threshold": scores["conf_threshold"],
        "iou_threshold": load_params("evaluate")["iou"],
        "metrics": scores,
        "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    shutil.copy2(onnx_path, PRODUCTION_DIR / "best.onnx")
    (PRODUCTION_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2), "utf-8")
    # best.pt and the drift reference belong to the previous model: rebuild them, then dvc add.
    get_run_logger().info("Next: src.monitoring.reference, dvc add models/production, restart API")


@flow(name="firewatch-retraining", log_prints=True)
def retraining_flow(smoke_test: bool = False, force: bool = False) -> str:
    logger = get_run_logger()
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI))
    drift = check_drift()
    if not drift["drift_detected"] and not force:
        logger.info("No drift: nothing to do")
        return "no_drift"

    pull_data()
    best, report, params = train(smoke_test)
    candidate_path = export_onnx(best, params)
    candidate = evaluate(candidate_path)
    metadata = json.loads((PRODUCTION_DIR / "metadata.json").read_text(encoding="utf-8"))
    production = evaluate(str(PRODUCTION_DIR / "best.onnx"), metadata["conf_threshold"])
    version = register(report["run_id"], candidate_path, candidate)

    for m in (*GATE_METRICS, "false_alarm_rate"):
        logger.info("%s: candidate %.3f / production %.3f", m, candidate[m], production[m])
    promotable = is_promotable(
        candidate,
        production,
        load_params("retrain")["max_regression"],
        load_params("evaluate")["max_false_alarm_rate"],
    )
    if smoke_test or not promotable:
        logger.info("v%s stays in Staging, production is unchanged", version)
        return "staging"
    promote(version, candidate_path, report, params, candidate)
    logger.info("v%s promoted to Production", version)
    return "promoted"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    retraining_flow(smoke_test=args.smoke_test, force=args.force)
