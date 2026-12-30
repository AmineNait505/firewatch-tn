"""Production monitoring: Prometheus metrics and data-drift detection.

Every analysed image gives a few numbers (brightness, contrast, ...). The last `window`
images are compared with a reference saved at release time (drift_reference.json):
  * PSI: how much the histogram moved (>= 0.20 = significant change);
  * KS test: probability that both samples come from the same distribution.
drift_share = share of features whose KS p-value is below 0.05.
Drift is detected when drift_share >= 0.30, or when one PSI >= 0.20.
"""

from __future__ import annotations

import json
import math
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

FEATURES = ("brightness", "contrast", "saturation", "sharpness", "confidence")
STATS_SIZE = 320  # images are reduced to this size so that sharpness is comparable


def image_stats(image: Image.Image) -> dict[str, float]:
    small = image.convert("RGB")
    small.thumbnail((STATS_SIZE, STATS_SIZE))
    gray = np.asarray(small.convert("L"), dtype=np.float32)
    saturation = np.asarray(small.convert("HSV"), dtype=np.float32)[..., 1]
    padded = np.pad(gray, 1, mode="edge")
    laplacian = (
        padded[:-2, 1:-1] + padded[2:, 1:-1] + padded[1:-1, :-2] + padded[1:-1, 2:] - 4 * gray
    )
    return {
        "brightness": float(gray.mean()),
        "contrast": float(gray.std()),
        "saturation": float(saturation.mean()),
        "sharpness": float(laplacian.var()),
    }


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 5) -> float:
    """Population Stability Index, on bins that hold equal shares of the reference."""
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)[1:-1]))
    size = len(edges) + 1
    ref = np.bincount(np.searchsorted(edges, reference, side="right"), minlength=size)
    cur = np.bincount(np.searchsorted(edges, current, side="right"), minlength=size)
    ref_share = np.clip(ref / len(reference), 1e-3, None)
    cur_share = np.clip(cur / len(current), 1e-3, None)
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def ks_pvalue(reference: np.ndarray, current: np.ndarray) -> float:
    """Two-sample Kolmogorov-Smirnov test (asymptotic p-value; avoids SciPy in the image)."""
    ref, cur = np.sort(reference), np.sort(current)
    points = np.concatenate([ref, cur])
    cdf_ref = np.searchsorted(ref, points, side="right") / len(ref)
    cdf_cur = np.searchsorted(cur, points, side="right") / len(cur)
    distance = float(np.abs(cdf_ref - cdf_cur).max())
    lam = distance * math.sqrt(len(ref) * len(cur) / (len(ref) + len(cur)))
    if lam < 0.2:
        return 1.0
    total = sum((-1) ** (k - 1) * math.exp(-2 * (k * lam) ** 2) for k in range(1, 101))
    return min(1.0, max(0.0, 2 * total))


class DriftMonitor:
    """Sliding window of the last images, compared with the reference sample."""

    def __init__(self, reference: dict):
        config = reference["config"]
        self.window = int(config["window"])
        self.min_samples = int(config["min_samples"])
        self.psi_threshold = float(config["psi_threshold"])
        self.ks_alpha = float(config["ks_alpha"])
        self.share_threshold = float(config["drift_share_threshold"])
        self.reference = {k: np.array(reference["features"][k], dtype=float) for k in FEATURES}
        self.values = {k: deque(maxlen=self.window) for k in FEATURES}

    @classmethod
    def from_file(cls, path: str | Path) -> DriftMonitor | None:
        path = Path(path)
        return cls(json.loads(path.read_text(encoding="utf-8"))) if path.exists() else None

    def add(self, stats: dict[str, float]) -> None:
        for name in FEATURES:
            self.values[name].append(stats[name])

    def report(self) -> dict:
        samples = len(self.values[FEATURES[0]])
        ready = samples >= self.min_samples
        features = {}
        if ready:
            for name in FEATURES:
                current = np.array(self.values[name])
                psi_value = psi(self.reference[name], current)
                p_value = ks_pvalue(self.reference[name], current)
                features[name] = {
                    "psi": round(psi_value, 4),
                    "ks_pvalue": round(p_value, 6),
                    "reference_mean": round(float(self.reference[name].mean()), 3),
                    "current_mean": round(float(current.mean()), 3),
                    "drifted": p_value < self.ks_alpha,
                }
        share = sum(f["drifted"] for f in features.values()) / len(FEATURES)
        max_psi = max((f["psi"] for f in features.values()), default=0.0)
        return {
            "ready": ready,
            "samples": samples,
            "min_samples": self.min_samples,
            "drift_share": round(share, 3),
            "drift_share_threshold": self.share_threshold,
            "drift_detected": share >= self.share_threshold or max_psi >= self.psi_threshold,
            "features": features,
        }


class Metrics:
    """All the Prometheus metrics of the API, in their own registry."""

    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        r = self.registry
        self.requests = Counter(
            "firewatch_requests_total", "HTTP requests", ["path", "status"], registry=r
        )
        self.inference = Histogram(
            "firewatch_inference_seconds",
            "ONNX Runtime forward pass",
            buckets=(0.025, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2),
            registry=r,
        )
        self.images = Counter("firewatch_images_total", "Images analysed", registry=r)
        self.alerts = Counter("firewatch_alerts_total", "Images with smoke or fire", registry=r)
        self.detections = Counter(
            "firewatch_detections_total", "Boxes detected", ["class_name"], registry=r
        )
        self.model_loaded = Gauge("firewatch_model_loaded", "1 if a model is loaded", registry=r)
        self.model_info = Gauge(
            "firewatch_model_info", "Model being served", ["version", "architecture"], registry=r
        )
        self.drift_share = Gauge(
            "firewatch_drift_share", "Share of drifted features (0 to 1)", registry=r
        )
        self.drift_detected = Gauge(
            "firewatch_drift_detected", "1 if the images drifted", registry=r
        )
        self.drift_samples = Gauge(
            "firewatch_drift_window_images", "Images in the drift window", registry=r
        )
        self.drift_psi = Gauge("firewatch_drift_psi", "PSI per feature", ["feature"], registry=r)
        self.drift_pvalue = Gauge(
            "firewatch_drift_ks_pvalue", "KS p-value per feature", ["feature"], registry=r
        )

    def record_prediction(self, class_names: list[str], inference_ms: float) -> None:
        self.images.inc()
        self.inference.observe(inference_ms / 1000)
        if class_names:
            self.alerts.inc()
        for name in class_names:
            self.detections.labels(name).inc()

    def update_drift(self, report: dict) -> None:
        self.drift_share.set(report["drift_share"])
        self.drift_detected.set(report["drift_detected"])
        self.drift_samples.set(report["samples"])
        for name, feature in report["features"].items():
            self.drift_psi.labels(name).set(feature["psi"])
            self.drift_pvalue.labels(name).set(feature["ks_pvalue"])
