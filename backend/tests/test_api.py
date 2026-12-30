"""API tests. They run in CI without any trained model: the detector is mocked."""

from __future__ import annotations

import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.inference import RawDetection
from app.main import app


class FakeDetector:
    """Stands in for FireDetector: always finds one smoke plume."""

    metadata = {
        "name": "firewatch-yolo",
        "architecture": "yolov8n",
        "version": "test1234",
        "metrics": {"mAP50": 0.8},
    }
    class_names = {0: "smoke", 1: "fire"}
    input_size = 640
    conf_threshold = 0.25
    iou_threshold = 0.45

    def predict(self, image, conf=None):
        return [RawDetection(0, 0.91, (10.0, 20.0, 110.0, 120.0))], 12.5


def make_image_bytes(fmt: str = "PNG") -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (200, 150), (30, 120, 30)).save(buffer, format=fmt)
    return buffer.getvalue()


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture
def client_with_model(client):
    previous = app.state.detector
    app.state.detector = FakeDetector()
    yield client
    app.state.detector = previous


def test_health_without_model(client):
    app.state.detector = None
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is False
    assert isinstance(body["gpu_available"], bool)


def test_predict_returns_503_when_model_missing(client):
    app.state.detector = None
    files = {"file": ("x.png", make_image_bytes(), "image/png")}
    response = client.post("/predict", files=files)
    assert response.status_code == 503


def test_health_with_model(client_with_model):
    body = client_with_model.get("/health").json()
    assert body["model_loaded"] is True
    assert body["model_version"] == "test1234"


def test_metadata(client_with_model):
    body = client_with_model.get("/model/metadata").json()
    assert body["classes"] == {"0": "smoke", "1": "fire"}
    assert body["architecture"] == "yolov8n"


def test_predict_ok(client_with_model):
    files = {"file": ("forest.jpg", make_image_bytes("JPEG"), "image/jpeg")}
    response = client_with_model.post("/predict", files=files)
    assert response.status_code == 200
    body = response.json()
    assert body["alert"] is True
    assert body["num_detections"] == 1
    assert body["detections"][0]["class_name"] == "smoke"
    assert body["image_width"] == 200 and body["image_height"] == 150
    assert body["inference_ms"] == 12.5


def test_predict_rejects_non_image_content_type(client_with_model):
    files = {"file": ("notes.txt", b"hello", "text/plain")}
    assert client_with_model.post("/predict", files=files).status_code == 400


def test_predict_rejects_corrupted_image(client_with_model):
    files = {"file": ("broken.png", b"not really a png", "image/png")}
    assert client_with_model.post("/predict", files=files).status_code == 400


def test_predict_rejects_empty_file(client_with_model):
    files = {"file": ("empty.png", b"", "image/png")}
    assert client_with_model.post("/predict", files=files).status_code == 400


def test_predict_conf_out_of_range(client_with_model):
    files = {"file": ("x.png", make_image_bytes(), "image/png")}
    assert client_with_model.post("/predict?conf=5", files=files).status_code == 422


def test_visualize_returns_png(client_with_model):
    files = {"file": ("x.png", make_image_bytes(), "image/png")}
    response = client_with_model.post("/predict/visualize", files=files)
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    assert response.headers["x-num-detections"] == "1"
    Image.open(io.BytesIO(response.content)).verify()


def test_phone_photo_rotation_is_applied(client_with_model):
    exif = Image.Exif()
    exif[0x0112] = 6  # stored in landscape, must be displayed in portrait
    buffer = io.BytesIO()
    Image.new("RGB", (200, 150)).save(buffer, format="JPEG", exif=exif)
    files = {"file": ("phone.jpg", buffer.getvalue(), "image/jpeg")}
    body = client_with_model.post("/predict", files=files).json()
    assert (body["image_width"], body["image_height"]) == (150, 200)
