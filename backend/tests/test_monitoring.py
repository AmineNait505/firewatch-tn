"""Tests of the drift detection and of the /metrics and /drift endpoints."""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app
from app.monitoring import FEATURES, DriftMonitor, image_stats, ks_pvalue, psi
from tests.test_api import FakeDetector, make_image_bytes

CONFIG = {
    "window": 100,
    "min_samples": 20,
    "psi_threshold": 0.2,
    "ks_alpha": 0.05,
    "drift_share_threshold": 0.3,
}


def make_monitor() -> DriftMonitor:
    values = np.random.default_rng(0).normal(100, 10, 500).tolist()
    return DriftMonitor({"config": CONFIG, "features": {name: values for name in FEATURES}})


def fill(monitor: DriftMonitor, mean: float, count: int = 100) -> None:
    for value in np.random.default_rng(1).normal(mean, 10, count):
        monitor.add({name: float(value) for name in FEATURES})


def test_psi_and_ks():
    rng = np.random.default_rng(0)
    reference, same, moved = rng.normal(0, 1, 500), rng.normal(0, 1, 500), rng.normal(2, 1, 500)
    assert psi(reference, same) < 0.1 and ks_pvalue(reference, same) > 0.05
    assert psi(reference, moved) > 0.2 and ks_pvalue(reference, moved) < 0.001


def test_image_stats_see_a_dark_image():
    bright = image_stats(Image.new("RGB", (640, 480), (200, 200, 200)))
    dark = image_stats(Image.new("RGB", (640, 480), (20, 20, 20)))
    assert dark["brightness"] < bright["brightness"]
    assert dark["contrast"] == pytest.approx(0)


def test_no_drift_on_similar_images():
    monitor = make_monitor()
    fill(monitor, mean=100)
    report = monitor.report()
    assert report["ready"] and not report["drift_detected"]


def test_drift_detected_then_window_recovers():
    monitor = make_monitor()
    fill(monitor, mean=150)
    assert monitor.report()["drift_share"] == 1.0
    assert monitor.report()["drift_detected"]
    fill(monitor, mean=100)  # the window only keeps the last 100 images
    assert not monitor.report()["drift_detected"]


def test_no_decision_before_min_samples():
    monitor = make_monitor()
    fill(monitor, mean=150, count=5)
    report = monitor.report()
    assert not report["ready"] and not report["drift_detected"]


@pytest.fixture
def client():
    with TestClient(app) as c:
        app.state.detector = FakeDetector()
        app.state.drift = make_monitor()
        yield c


def test_metrics_count_predictions(client):
    files = {"file": ("x.png", make_image_bytes(), "image/png")}
    client.post("/predict", files=files)
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "firewatch_images_total 1.0" in response.text
    assert "firewatch_alerts_total 1.0" in response.text
    assert 'firewatch_detections_total{class_name="smoke"} 1.0' in response.text
    assert 'firewatch_requests_total{path="/predict",status="200"} 1.0' in response.text


def test_drift_endpoint(client):
    fill(app.state.drift, mean=150)
    body = client.get("/drift").json()
    assert body["drift_detected"] is True
    assert set(body["features"]) == set(FEATURES)


def test_high_threshold_is_not_added_to_the_window(client):
    files = {"file": ("x.png", make_image_bytes(), "image/png")}
    client.post("/predict?conf=0.9", files=files)
    assert client.get("/drift").json()["samples"] == 0
    client.post("/predict", files=files)
    assert client.get("/drift").json()["samples"] == 1


def test_drift_returns_503_without_reference(client):
    app.state.drift = None
    assert client.get("/drift").status_code == 503
