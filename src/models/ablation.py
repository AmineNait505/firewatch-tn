"""Ablation study: train every configuration of params.yaml -> ablation and compare them.

Usage:
    python -m src.models.ablation                     # all runs
    python -m src.models.ablation yolov8n yolo11s     # only these runs

Rules that keep the comparison fair:
  * same data subset, seed and number of epochs; each ablation changes ONE factor;
  * the ranking uses the VAL split only. TEST is kept for the final model (evaluate.py).

Finished runs are saved in reports/ablation/<name>.json and skipped next time, so the study
can continue after a Kaggle session stops. A saved run is redone if its parameters changed.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

from ultralytics import YOLO
from ultralytics.utils.torch_utils import get_flops

from src.models.evaluate import image_scores
from src.models.metrics import alert_metrics, choose_threshold
from src.models.train import train_run
from src.utils.paths import load_params

OUT_DIR = Path("reports/ablation")
SUMMARY = Path("reports/ablation.csv")


def build_runs(train: dict, ablation: dict) -> dict[str, dict]:
    """Full parameters of each run = train, then ablation.base, then the run's own changes."""
    runs = {}
    for name, changes in ablation["runs"].items():
        params = {**train, **ablation["base"], **(changes or {})}
        unknown = set(params) - set(train)
        if unknown:
            raise SystemExit(f"Unknown parameter(s) in ablation run {name}: {sorted(unknown)}")
        runs[name] = params
    return runs


def is_done(path: Path, params: dict) -> bool:
    return path.exists() and json.loads(path.read_text(encoding="utf-8"))["params"] == params


def run_one(name: str, params: dict, eval_params: dict) -> dict:
    best, report = train_run(params, f"ablation-{name}", tags={"study": "ablation"})
    model = YOLO(str(best))
    scores = image_scores(model, "val", eval_params["iou"], params["imgsz"])
    threshold = choose_threshold(scores["negative"], eval_params["max_false_alarm_rate"])
    parameters = sum(p.numel() for p in model.model.parameters())
    return {
        **report,
        "conf_threshold": threshold,
        **alert_metrics(scores, threshold),
        "params_millions": round(parameters / 1e6, 2),
        "gflops": round(get_flops(model.model, params["imgsz"]), 1),
        "params": params,
    }


def write_summary(names: list[str]) -> None:
    """One line per finished run, best VAL mAP50-95 first."""
    rows = []
    for name in names:
        path = OUT_DIR / f"{name}.json"
        if path.exists():
            result = json.loads(path.read_text(encoding="utf-8"))
            rows.append({"name": name, **{k: v for k, v in result.items() if k != "params"}})
    if not rows:
        return
    rows.sort(key=lambda r: r["mAP50-95"], reverse=True)
    with open(SUMMARY, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(
            f"{r['name']:<20} mAP50-95={r['mAP50-95']:.3f} mAP50={r['mAP50']:.3f} "
            f"smoke recall={r['smoke_image_recall']:.3f} false alarms={r['false_alarm_rate']:.3f}"
        )


def main() -> None:
    runs = build_runs(load_params("train"), load_params("ablation"))
    selected = sys.argv[1:] or list(runs)
    unknown = set(selected) - set(runs)
    if unknown:
        raise SystemExit(f"Unknown run(s) {sorted(unknown)}. Available: {list(runs)}")
    eval_params = load_params("evaluate")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name in selected:
        path = OUT_DIR / f"{name}.json"
        if is_done(path, runs[name]):
            print(f"{name}: already done, skipped")
            continue
        result = run_one(name, runs[name], eval_params)
        path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    write_summary(list(runs))


if __name__ == "__main__":
    main()
