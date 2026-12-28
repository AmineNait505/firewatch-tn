"""Evaluate the trained model on the untouched TEST split and export it to ONNX.

Outputs:
    reports/metrics.json   test metrics (mAP, per-class AP, recall, false-alarm rate, latency)
    models/best.onnx       ONNX export used by the FastAPI backend
    models/metadata.json   what GET /model/metadata returns

The metrics and the ONNX file are logged into the same MLflow run as training,
and the ONNX model is registered in the MLflow Model Registry ("firewatch-yolo").
"""

from __future__ import annotations

import json
import os
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import numpy as np
import onnx
import onnxruntime as ort
from ultralytics import YOLO, settings

from src.models.metrics import alert_metrics, choose_threshold
from src.utils.paths import PROCESSED_DIR, load_params, runtime_data_yaml

MODELS_DIR = Path("models")
METRICS_FILE = Path("reports/metrics.json")
TRAIN_REPORT = Path("reports/train_run.json")
REGISTERED_NAME = "firewatch-yolo"
DEFAULT_TRACKING_URI = "sqlite:///mlflow.db"


def image_scores(model: YOLO, split: str, iou: float, imgsz: int) -> dict[str, np.ndarray]:
    """Best score per image, grouped by what the image really contains.

    negative / positive use the best score over all classes; smoke / fire use the best
    score of that class, on the images that contain it.
    """
    names = {int(k): v for k, v in model.names.items()}
    images = sorted((PROCESSED_DIR / split / "images").iterdir())
    labels_dir = PROCESSED_DIR / split / "labels"
    groups: dict[str, list[float]] = {"negative": [], "positive": [], "smoke": [], "fire": []}
    for start in range(0, len(images), 32):
        batch = images[start : start + 32]
        results = model.predict(
            [str(p) for p in batch], conf=0.01, iou=iou, imgsz=imgsz, rect=False, verbose=False
        )
        for path, result in zip(batch, results):
            label = labels_dir / f"{path.stem}.txt"
            lines = label.read_text(encoding="utf-8").splitlines() if label.exists() else []
            present = {names[int(line.split()[0])] for line in lines if line.strip()}
            best = {name: 0.0 for name in names.values()}
            for cls, conf in zip(result.boxes.cls.tolist(), result.boxes.conf.tolist()):
                best[names[int(cls)]] = max(best[names[int(cls)]], conf)
            groups["positive" if present else "negative"].append(max(best.values()))
            for name in present:
                groups[name].append(best[name])
    return {k: np.array(v) for k, v in groups.items()}


def onnx_latency_ms(onnx_path: Path, imgsz: int, runs: int = 20) -> float:
    """Median CPU latency of one forward pass with ONNX Runtime."""
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    dummy = np.random.rand(1, 3, imgsz, imgsz).astype(np.float32)
    session.run(None, {name: dummy})  # warm-up
    timings = []
    for _ in range(runs):
        start = time.perf_counter()
        session.run(None, {name: dummy})
        timings.append((time.perf_counter() - start) * 1000)
    return float(np.median(timings))


def main() -> None:
    eval_params = load_params("evaluate")
    train_params = load_params("train")
    imgsz = train_params["imgsz"]
    settings.update({"mlflow": False})

    model = YOLO(str(MODELS_DIR / "best.pt"))
    names = {int(k): v for k, v in model.names.items()}

    # 1. Detection metrics on the TEST split (never seen during training)
    val = model.val(
        data=runtime_data_yaml(),
        split="test",
        imgsz=imgsz,
        conf=0.001,
        iou=0.6,
        project=str(Path("runs").resolve()),
        name="evaluate",
        exist_ok=True,
        verbose=False,
    )
    per_class_ap50 = {
        names[int(c)]: float(val.box.ap50[i]) for i, c in enumerate(val.box.ap_class_index)
    }
    per_class_recall = {
        names[int(c)]: float(val.box.r[i]) for i, c in enumerate(val.box.ap_class_index)
    }

    # 2. Operational metrics: the threshold is chosen on VAL, then applied once to TEST
    iou = eval_params["iou"]
    val_scores = image_scores(model, "val", iou, imgsz)
    threshold = choose_threshold(val_scores["negative"], eval_params["max_false_alarm_rate"])
    test_scores = image_scores(model, "test", iou, imgsz)

    # 3. ONNX export + latency
    exported = Path(
        model.export(
            format="onnx",
            imgsz=imgsz,
            half=eval_params["export_half"],
            dynamic=False,
            simplify=False,
            opset=17,  # INT8 per-channel quantization needs opset >= 13
        )
    )
    onnx_path = MODELS_DIR / "best.onnx"
    shutil.move(str(exported), onnx_path)
    latency = onnx_latency_ms(onnx_path, imgsz)

    metrics = {
        "mAP50": float(val.box.map50),
        "mAP50-95": float(val.box.map),
        "precision": float(val.box.mp),
        "recall": float(val.box.mr),
        "ap50_per_class": per_class_ap50,
        "recall_per_class": per_class_recall,
        "conf_threshold": threshold,
        **alert_metrics(test_scores, threshold),
        "negative_test_images": len(test_scores["negative"]),
        "onnx_cpu_latency_ms": latency,
    }
    METRICS_FILE.parent.mkdir(parents=True, exist_ok=True)
    METRICS_FILE.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    run_id = json.loads(TRAIN_REPORT.read_text())["run_id"] if TRAIN_REPORT.exists() else None
    metadata = {
        "name": REGISTERED_NAME,
        "architecture": train_params["model"].replace(".pt", ""),
        "version": (run_id or "local")[:8],
        "classes": names,
        "input_size": imgsz,
        "conf_threshold": threshold,
        "iou_threshold": eval_params["iou"],
        "metrics": {k: v for k, v in metrics.items() if isinstance(v, (int, float))},
        "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (MODELS_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # 4. MLflow: log into the training run and register the ONNX model
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI))
    mlflow.set_experiment(train_params["experiment"])
    with mlflow.start_run(run_id=run_id):
        flat = {f"test_{k}": v for k, v in metrics.items() if isinstance(v, (int, float))}
        flat.update({f"test_ap50_{k}": v for k, v in per_class_ap50.items()})
        flat.update({f"test_recall_{k}": v for k, v in per_class_recall.items()})
        mlflow.log_metrics(flat)
        mlflow.log_artifact(str(METRICS_FILE), artifact_path="reports")
        mlflow.log_artifact(str(MODELS_DIR / "metadata.json"), artifact_path="reports")
        mlflow.onnx.log_model(
            onnx.load(str(onnx_path)), name="onnx-model", registered_model_name=REGISTERED_NAME
        )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
