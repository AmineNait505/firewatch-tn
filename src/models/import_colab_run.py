"""Record the final Colab training in our MLflow server, then set the model to Production.

The final YOLO11s was trained on Colab. This script copies its real results (reports/final/)
into MLflow; it does not train anything. The run is tagged with its original Colab run id.

Usage: MLFLOW_TRACKING_URI=http://localhost:5000 python -m src.models.import_colab_run
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import mlflow
import onnx

from src.models.registry import REGISTERED_NAME, set_status
from src.models.train import DEFAULT_TRACKING_URI, log_epoch_metrics
from src.utils.paths import load_params

REPORTS = Path("reports/final")
PRODUCTION_DIR = Path("models/production")
DATASET = "kaggle:sayedgamal99/smoke-fire-detection-yolo"


def read(name: str) -> dict:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def main() -> None:
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI))
    params = load_params("train")
    report, metrics, quantization = map(
        read, ("train_run.json", "metrics.json", "quantization.json")
    )
    if params["model"] != report["model"]:
        raise SystemExit("params.yaml does not describe the final model")
    mlflow.set_experiment(params["experiment"])
    found = mlflow.search_runs(filter_string=f"tags.colab_run_id = '{report['run_id']}'")
    if len(found):
        raise SystemExit(f"Already imported: run {found.run_id[0]}")

    tags = {"stage": "train", "source": "colab", "colab_run_id": report["run_id"]}
    with mlflow.start_run(run_name=f"final-{report['run_name']}", tags=tags):
        logged = {k: v for k, v in params.items() if k not in ("device", "experiment")}
        mlflow.log_params({**logged, "dataset_md5": DATASET})
        log_epoch_metrics(REPORTS / "results.csv")
        best = {k: v for k, v in report.items() if isinstance(v, float)}
        mlflow.log_metrics({f"best_{k}": v for k, v in best.items()})
        test = {f"test_{k}": v for k, v in metrics.items() if isinstance(v, (int, float))}
        test.update({f"test_ap50_{k}": v for k, v in metrics["ap50_per_class"].items()})
        test.update({f"test_recall_{k}": v for k, v in metrics["recall_per_class"].items()})
        mlflow.log_metrics(test)
        for name, scores in quantization.items():
            mlflow.log_metrics({f"{name}_{k}": v for k, v in scores.items()})
        mlflow.log_artifacts(str(REPORTS), artifact_path="reports")
        if (PRODUCTION_DIR / "best.pt").exists():
            mlflow.log_artifact(str(PRODUCTION_DIR / "best.pt"), artifact_path="weights")
        info = mlflow.onnx.log_model(
            onnx.load(str(PRODUCTION_DIR / "best.onnx")),
            name="onnx-model",
            registered_model_name=REGISTERED_NAME,
        )
    set_status(str(info.registered_model_version), "Production")
    print(f"{REGISTERED_NAME} v{info.registered_model_version} -> Production")


if __name__ == "__main__":
    main()
