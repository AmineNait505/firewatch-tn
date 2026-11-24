"""Train a YOLO fire/smoke detector and track the run in MLflow.

Usage:
    python -m src.models.train            # uses params.yaml -> train
    MLFLOW_TRACKING_URI=http://127.0.0.1:5000 python -m src.models.train

Logged to MLflow:
    params    : model, epochs, imgsz, batch, patience, dataset version (DVC hash)
    metrics   : precision, recall, mAP50, mAP50-95 and losses, per epoch
    artifacts : best.pt, results.csv, training curves, confusion matrix, PR curve
"""

from __future__ import annotations

import csv
import json
import os
import shutil
from pathlib import Path

import mlflow
import yaml
from ultralytics import YOLO, settings

from src.utils.paths import load_params, runtime_data_yaml

MODELS_DIR = Path("models")
REPORT_FILE = Path("reports/train_run.json")
DEFAULT_TRACKING_URI = "sqlite:///mlflow.db"  # local DB-backed store: enables the Model Registry


def dataset_version() -> str:
    """Return the DVC hash of data/raw, so each run is linked to its data version."""
    dvc_file = Path("data/raw.dvc")
    if not dvc_file.exists():
        return "untracked"
    with open(dvc_file, encoding="utf-8") as f:
        return yaml.safe_load(f)["outs"][0]["md5"]


def clean_metric_name(name: str) -> str:
    # "metrics/mAP50-95(B)" -> "mAP50-95"  ;  "train/box_loss" -> "train_box_loss"
    name = name.strip().replace("(B)", "")
    if name.startswith("metrics/"):
        name = name[len("metrics/") :]
    return name.replace("/", "_").replace("(", "").replace(")", "")


def log_epoch_metrics(results_csv: Path) -> dict:
    """Replay Ultralytics' results.csv into MLflow, one step per epoch."""
    last: dict = {}
    with open(results_csv, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            row = {k.strip(): v for k, v in row.items()}
            epoch = int(float(row.pop("epoch")))
            metrics = {}
            for key, value in row.items():
                try:
                    metrics[clean_metric_name(key)] = float(value)
                except (TypeError, ValueError):
                    continue
            mlflow.log_metrics(metrics, step=epoch)
            last = metrics
    return last


def main() -> None:
    params = load_params("train")
    settings.update({"mlflow": False})  # we log to MLflow ourselves (no duplicate runs)

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI))
    mlflow.set_experiment(params["experiment"])

    data_yaml = runtime_data_yaml()
    run_name = f"{Path(params['model']).stem}-e{params['epochs']}-{params['imgsz']}"

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(
            {
                "model": params["model"],
                "epochs": params["epochs"],
                "imgsz": params["imgsz"],
                "batch": params["batch"],
                "patience": params["patience"],
                "dataset_md5": dataset_version(),
            }
        )
        mlflow.set_tag("stage", "train")

        model = YOLO(params["model"])
        model.train(
            data=data_yaml,
            epochs=params["epochs"],
            imgsz=params["imgsz"],
            batch=params["batch"],
            patience=params["patience"],
            device=params["device"] or None,
            project=str(Path("runs").resolve()),
            name=run_name,
            exist_ok=True,
            seed=42,
            deterministic=True,
            verbose=False,
        )

        save_dir = Path(model.trainer.save_dir)
        final_metrics = log_epoch_metrics(save_dir / "results.csv")

        for artifact in [
            "results.csv",
            "results.png",
            "confusion_matrix.png",
            "BoxPR_curve.png",
            "BoxF1_curve.png",
            "PR_curve.png",
            "F1_curve.png",
        ]:
            if (save_dir / artifact).exists():
                mlflow.log_artifact(str(save_dir / artifact), artifact_path="plots")

        best = save_dir / "weights" / "best.pt"
        MODELS_DIR.mkdir(exist_ok=True)
        shutil.copy2(best, MODELS_DIR / "best.pt")
        mlflow.log_artifact(str(MODELS_DIR / "best.pt"), artifact_path="weights")

        report = {
            "run_id": run.info.run_id,
            "run_name": run_name,
            "model": params["model"],
            "mAP50": final_metrics.get("mAP50"),
            "mAP50-95": final_metrics.get("mAP50-95"),
            "precision": final_metrics.get("precision"),
            "recall": final_metrics.get("recall"),
        }
        REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
        REPORT_FILE.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
