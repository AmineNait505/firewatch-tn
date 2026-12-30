"""Pydantic schemas: every response of the API is validated against these models."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())


class BoundingBox(StrictModel):
    x1: float = Field(..., ge=0, description="Left edge, in pixels of the original image")
    y1: float = Field(..., ge=0, description="Top edge")
    x2: float = Field(..., ge=0, description="Right edge")
    y2: float = Field(..., ge=0, description="Bottom edge")


class Detection(StrictModel):
    class_id: int = Field(..., ge=0, examples=[0])
    class_name: str = Field(..., examples=["smoke"])
    confidence: float = Field(..., ge=0, le=1, examples=[0.87])
    bbox: BoundingBox


class PredictionResponse(StrictModel):
    alert: bool = Field(..., description="True if smoke or fire is detected")
    num_detections: int = Field(..., ge=0)
    detections: list[Detection]
    image_width: int = Field(..., gt=0)
    image_height: int = Field(..., gt=0)
    inference_ms: float = Field(..., ge=0, description="Model forward pass only")
    total_ms: float = Field(..., ge=0, description="Server-side time: decode + inference + NMS")
    model_version: str


class HealthResponse(StrictModel):
    status: str = Field(..., examples=["ok"])
    model_loaded: bool
    model_version: str | None = None
    gpu_available: bool
    providers: list[str]


class ModelMetadata(StrictModel):
    name: str
    architecture: str
    version: str
    classes: dict[int, str]
    input_size: int
    conf_threshold: float
    iou_threshold: float
    metrics: dict[str, float | int]
    exported_at: str | None = None


class ErrorResponse(StrictModel):
    detail: str


class FeatureDrift(StrictModel):
    psi: float = Field(..., description="Population Stability Index, >= 0.20 = significant")
    ks_pvalue: float = Field(..., ge=0, le=1, description="Kolmogorov-Smirnov p-value")
    reference_mean: float
    current_mean: float
    drifted: bool = Field(..., description="KS p-value below 0.05")


class DriftReport(StrictModel):
    ready: bool = Field(..., description="False until enough images have been analysed")
    samples: int = Field(..., ge=0)
    min_samples: int
    drift_share: float = Field(..., ge=0, le=1, description="Share of drifted features")
    drift_share_threshold: float
    drift_detected: bool
    features: dict[str, FeatureDrift]
