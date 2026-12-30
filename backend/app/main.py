"""FireWatch TN — FastAPI inference service.

Run locally:   uvicorn app.main:app --reload --port 8000   (from the backend/ folder)
Swagger:       http://localhost:8000/docs
"""

from __future__ import annotations

import io
import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import onnxruntime as ort
from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app.inference import FireDetector, RawDetection
from app.monitoring import DriftMonitor, Metrics, image_stats
from app.schemas import (
    BoundingBox,
    Detection,
    DriftReport,
    ErrorResponse,
    HealthResponse,
    ModelMetadata,
    PredictionResponse,
)

logger = logging.getLogger("firewatch")

MODEL_PATH = Path(os.getenv("MODEL_PATH", "../models/best.onnx"))
METADATA_PATH = Path(os.getenv("METADATA_PATH", "../models/metadata.json"))
DRIFT_REFERENCE_PATH = Path(
    os.getenv("DRIFT_REFERENCE_PATH", str(METADATA_PATH.with_name("drift_reference.json")))
)
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "10"))
CLASS_COLORS = {"smoke": (120, 144, 156), "fire": (244, 81, 30)}


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.detector = None
    app.state.metrics = Metrics()
    app.state.drift = DriftMonitor.from_file(DRIFT_REFERENCE_PATH)
    if MODEL_PATH.exists():
        app.state.detector = FireDetector(MODEL_PATH, METADATA_PATH)
        logger.info("Model loaded from %s", MODEL_PATH)
    else:
        logger.warning("No model at %s: /predict will answer 503", MODEL_PATH)
    yield


app = FastAPI(
    title="FireWatch TN API",
    description="Early wildfire detection (smoke & fire) with a YOLO model served by ONNX Runtime.",
    version="0.1.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "http://localhost:5173,http://localhost:3000").split(
        ","
    ),
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def count_requests(request: Request, call_next):
    response = await call_next(request)
    route = request.scope.get("route")  # the route, not the raw URL: a bounded set of labels
    path = getattr(route, "path", "unknown")
    if path != "/metrics":
        app.state.metrics.requests.labels(path, str(response.status_code)).inc()
    return response


def get_detector() -> FireDetector:
    detector = app.state.detector
    if detector is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")
    return detector


async def read_image(file: UploadFile) -> Image.Image:
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image (jpg, png, ...)")
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty file")
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(status_code=400, detail=f"Image larger than {MAX_UPLOAD_MB} MB")
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="File is not a valid image")
    # Phones store the rotation in EXIF: apply it, as browsers do, so that boxes match the display.
    return ImageOps.exif_transpose(image).convert("RGB")


async def analyse(
    detector: FireDetector, image: Image.Image, conf: float | None
) -> tuple[list[RawDetection], float]:
    """Run the model, then record the result in the metrics and in the drift window."""
    raw, inference_ms = await run_in_threadpool(detector.predict, image, conf)
    names = [detector.class_names.get(d.class_id, str(d.class_id)) for d in raw]
    app.state.metrics.record_prediction(names, inference_ms)
    # Above the default threshold, weaker detections are hidden: not comparable with the reference.
    limit = detector.conf_threshold
    if app.state.drift is not None and (conf is None or conf <= limit):
        stats = await run_in_threadpool(image_stats, image)
        stats["confidence"] = max((d.confidence for d in raw if d.confidence >= limit), default=0.0)
        app.state.drift.add(stats)
    return raw, inference_ms


def to_schema(det: RawDetection, names: dict[int, str]) -> Detection:
    x1, y1, x2, y2 = det.box
    return Detection(
        class_id=det.class_id,
        class_name=names.get(det.class_id, str(det.class_id)),
        confidence=round(det.confidence, 4),
        bbox=BoundingBox(x1=round(x1, 1), y1=round(y1, 1), x2=round(x2, 1), y2=round(y2, 1)),
    )


ERRORS = {400: {"model": ErrorResponse}, 503: {"model": ErrorResponse}}


@app.get("/health", response_model=HealthResponse, tags=["monitoring"])
async def health() -> HealthResponse:
    detector: FireDetector | None = app.state.detector
    return HealthResponse(
        status="ok",
        model_loaded=detector is not None,
        model_version=detector.metadata.get("version") if detector else None,
        gpu_available="CUDAExecutionProvider" in ort.get_available_providers(),
        providers=ort.get_available_providers(),
    )


@app.get("/drift", response_model=DriftReport, responses=ERRORS, tags=["monitoring"])
async def drift() -> DriftReport:
    if app.state.drift is None:
        raise HTTPException(status_code=503, detail="No drift reference loaded")
    return DriftReport(**app.state.drift.report())


@app.get("/metrics", response_class=Response, tags=["monitoring"])
async def metrics() -> Response:
    """Prometheus scrapes this endpoint every few seconds."""
    m, detector = app.state.metrics, app.state.detector
    m.model_loaded.set(detector is not None)
    if detector is not None:
        meta = detector.metadata
        m.model_info.labels(
            str(meta.get("version", "unknown")), str(meta.get("architecture", "unknown"))
        ).set(1)
    if app.state.drift is not None:
        m.update_drift(app.state.drift.report())
    return Response(generate_latest(m.registry), media_type=CONTENT_TYPE_LATEST)


@app.get("/model/metadata", response_model=ModelMetadata, responses=ERRORS, tags=["model"])
async def model_metadata(detector: FireDetector = Depends(get_detector)) -> ModelMetadata:
    meta = detector.metadata
    return ModelMetadata(
        name=meta.get("name", "firewatch-yolo"),
        architecture=meta.get("architecture", "unknown"),
        version=meta.get("version", "unknown"),
        classes=detector.class_names,
        input_size=detector.input_size,
        conf_threshold=detector.conf_threshold,
        iou_threshold=detector.iou_threshold,
        metrics=meta.get("metrics", {}),
        exported_at=meta.get("exported_at"),
    )


@app.post("/predict", response_model=PredictionResponse, responses=ERRORS, tags=["inference"])
async def predict(
    file: UploadFile = File(..., description="Image to analyse"),
    conf: float | None = Query(None, ge=0.01, le=1.0, description="Override the threshold"),
    detector: FireDetector = Depends(get_detector),
) -> PredictionResponse:
    start = time.perf_counter()
    image = await read_image(file)
    raw, inference_ms = await analyse(detector, image, conf)
    detections = [to_schema(d, detector.class_names) for d in raw]
    return PredictionResponse(
        alert=len(detections) > 0,
        num_detections=len(detections),
        detections=detections,
        image_width=image.width,
        image_height=image.height,
        inference_ms=round(inference_ms, 2),
        total_ms=round((time.perf_counter() - start) * 1000, 2),
        model_version=str(detector.metadata.get("version", "unknown")),
    )


@app.post(
    "/predict/visualize",
    responses={200: {"content": {"image/png": {}}}, **ERRORS},
    response_class=StreamingResponse,
    tags=["inference"],
)
async def predict_visualize(
    file: UploadFile = File(...),
    conf: float | None = Query(None, ge=0.01, le=1.0),
    detector: FireDetector = Depends(get_detector),
) -> StreamingResponse:
    start = time.perf_counter()
    image = await read_image(file)
    raw, inference_ms = await analyse(detector, image, conf)
    draw = ImageDraw.Draw(image)
    width = max(2, image.width // 250)
    for det in raw:
        name = detector.class_names.get(det.class_id, str(det.class_id))
        color = CLASS_COLORS.get(name, (255, 255, 0))
        draw.rectangle(det.box, outline=color, width=width)
        label = f"{name} {det.confidence:.2f}"
        tx, ty = det.box[0], max(0, det.box[1] - 14)
        draw.rectangle([tx, ty, tx + 7 * len(label), ty + 14], fill=color)
        draw.text((tx + 2, ty + 1), label, fill=(255, 255, 255))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    buffer.seek(0)
    headers = {
        "X-Inference-Ms": f"{inference_ms:.2f}",
        "X-Total-Ms": f"{(time.perf_counter() - start) * 1000:.2f}",
        "X-Num-Detections": str(len(raw)),
        "Access-Control-Expose-Headers": "X-Inference-Ms, X-Total-Ms, X-Num-Detections",
    }
    return StreamingResponse(buffer, media_type="image/png", headers=headers)
