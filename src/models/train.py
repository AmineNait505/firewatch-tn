"""Train a YOLO fire/smoke detector and track the run in MLflow.

Usage:
    python -m src.models.train            # uses params.yaml -> train
    MLFLOW_TRACKING_URI=http://127.0.0.1:5000 python -m src.models.train

Logged to MLflow:
    params    : every key of params.yaml -> train, plus the dataset version (DVC hash)
    metrics   : losses and mAP per epoch, then best_* = scores of best.pt on VAL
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
TRAIN_KEYS = (
    "epochs",
    "imgsz",
    "batch",
    "patience",
    "seed",
    "mosaic",
    "hsv_h",
    "hsv_s",
    "hsv_v",
)
PLOTS = (
    "results.csv",
    "results.png",
    "confusion_matrix.png",
    "confusion_matrix_normalized.png",
    "BoxPR_curve.png",
    "BoxF1_curve.png",
)


def dataset_version() -> str:
    """Return the DVC hash of data/raw, so each run is linked to its data version.

    DATASET_VERSION overrides it when data/raw is not the DVC copy (e.g. full D-Fire on Kaggle).
    """
    if os.getenv("DATASET_VERSION"):
        return os.environ["DATASET_VERSION"]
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


def build_model(params: dict) -> YOLO:
    """COCO weights (transfer learning), or the same architecture with random weights."""
    if params["pretrained"]:
        return YOLO(params["model"])
    return YOLO(params["model"].replace(".pt", ".yaml"))


def restore_checkpoint(backup: Path, save_dir: Path) -> bool:
    """Bring back an interrupted training saved in `backup`. Return True if there is one."""
    if not (backup / "last.pt").exists():
        return False
    (save_dir / "weights").mkdir(parents=True, exist_ok=True)
    for name in ("last.pt", "best.pt"):
        if (backup / name).exists():
            shutil.copy2(backup / name, save_dir / "weights" / name)
    if (backup / "results.csv").exists():
        shutil.copy2(backup / "results.csv", save_dir / "results.csv")
    return True


def backup_callback(backup: Path):
    """After each epoch, copy the training state to `backup` (e.g. a Google Drive folder)."""

    def on_model_save(trainer) -> None:
        backup.mkdir(parents=True, exist_ok=True)
        for src in (trainer.best, trainer.csv, trainer.last):
            if Path(src).exists():
                # Write then rename: a disconnection never leaves a half-written checkpoint.
                tmp = backup / f"{Path(src).name}.tmp"
                shutil.copy2(src, tmp)
                tmp.replace(backup / Path(src).name)

    return on_model_save


def train_run(params: dict, run_name: str, tags: dict | None = None) -> tuple[Path, dict]:
    """Train one configuration in one MLflow run. Return (best.pt, report)."""
    settings.update({"mlflow": False})  # we log to MLflow ourselves (no duplicate runs)
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI))
    mlflow.set_experiment(params["experiment"])
    data_yaml = runtime_data_yaml(params["fraction"], params["seed"])

    with mlflow.start_run(run_name=run_name) as run:
        logged = {k: v for k, v in params.items() if k not in ("device", "experiment")}
        mlflow.log_params({**logged, "dataset_md5": dataset_version()})
        mlflow.set_tags({"stage": "train", **(tags or {})})

        # CHECKPOINT_DIR is optional: with it, an interrupted training continues where it stopped.
        save_dir = Path("runs").resolve() / run_name
        backup = (
            Path(os.environ["CHECKPOINT_DIR"]) / run_name if os.getenv("CHECKPOINT_DIR") else None
        )
        resumed = backup is not None and restore_checkpoint(backup, save_dir)
        mlflow.set_tag("resumed", resumed)
        model = YOLO(str(save_dir / "weights" / "last.pt")) if resumed else build_model(params)
        if backup is not None:
            model.add_callback("on_model_save", backup_callback(backup))
        if resumed:
            model.train(resume=True, data=data_yaml, device=params["device"] or None)
        else:
            model.train(
                data=data_yaml,
                device=params["device"] or None,
                project=str(save_dir.parent),
                name=run_name,
                exist_ok=True,
                deterministic=True,
                verbose=False,
                pretrained=params["pretrained"],
                freeze=params["freeze"] or None,
                **{k: params[k] for k in TRAIN_KEYS},
            )

        save_dir = Path(model.trainer.save_dir)
        log_epoch_metrics(save_dir / "results.csv")
        # Ultralytics re-validates best.pt at the end: these are the scores of the saved
        # weights, not those of the last epoch.
        best_metrics = {clean_metric_name(k): float(v) for k, v in model.trainer.metrics.items()}
        mlflow.log_metrics({f"best_{k}": v for k, v in best_metrics.items()})

        for artifact in PLOTS:
            if (save_dir / artifact).exists():
                mlflow.log_artifact(str(save_dir / artifact), artifact_path="plots")
        best = save_dir / "weights" / "best.pt"
        mlflow.log_artifact(str(best), artifact_path="weights")

    report = {"run_id": run.info.run_id, "run_name": run_name, "model": params["model"]}
    report.update({k: best_metrics.get(k) for k in ("mAP50", "mAP50-95", "precision", "recall")})
    return best, report


def main() -> None:
    params = load_params("train")
    run_name = f"{Path(params['model']).stem}-e{params['epochs']}-{params['imgsz']}"
    best, report = train_run(params, run_name)

    MODELS_DIR.mkdir(exist_ok=True)
    shutil.copy2(best, MODELS_DIR / "best.pt")
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
