"""ONNX Runtime wrapper for the exported YOLO fire/smoke detector.

Pipeline: letterbox resize -> normalise to [0, 1] -> ONNX forward pass
          -> decode YOLOv8/11 output (1, 4 + n_classes, n_anchors)
          -> confidence filter -> per-class NMS -> boxes rescaled to the original image.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image


@dataclass
class RawDetection:
    class_id: int
    confidence: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in original-image pixels


def letterbox(image: Image.Image, size: int) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Resize keeping the aspect ratio and pad to size x size (grey, like Ultralytics)."""
    w, h = image.size
    scale = min(size / w, size / h)
    new_w, new_h = round(w * scale), round(h * scale)
    resized = image.resize((new_w, new_h), Image.BILINEAR)
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    pad_x, pad_y = (size - new_w) // 2, (size - new_h) // 2
    canvas.paste(resized, (pad_x, pad_y))
    tensor = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
    return tensor, scale, (pad_x, pad_y)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    """Plain NumPy non-maximum suppression. boxes: (N, 4) as x1, y1, x2, y2."""
    order = scores.argsort()[::-1]
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    keep: list[int] = []
    while order.size:
        i = int(order[0])
        keep.append(i)
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= iou_threshold]
    return keep


def postprocess(
    output: np.ndarray,
    conf_threshold: float,
    iou_threshold: float,
    scale: float,
    pad: tuple[int, int],
    original_size: tuple[int, int],
) -> list[RawDetection]:
    """Decode a raw YOLO output tensor of shape (1, 4 + n_classes, n_anchors)."""
    preds = output[0].T  # (n_anchors, 4 + n_classes)
    class_scores = preds[:, 4:]
    class_ids = class_scores.argmax(axis=1)
    confidences = class_scores.max(axis=1)
    mask = confidences >= conf_threshold
    if not mask.any():
        return []
    preds, class_ids, confidences = preds[mask], class_ids[mask], confidences[mask]

    cx, cy, w, h = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad[0]) / scale
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad[1]) / scale
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, original_size[0])
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, original_size[1])

    detections: list[RawDetection] = []
    for cls in np.unique(class_ids):  # NMS per class: smoke and fire may overlap
        idx = np.where(class_ids == cls)[0]
        for k in nms(boxes[idx], confidences[idx], iou_threshold):
            j = idx[k]
            detections.append(
                RawDetection(int(cls), float(confidences[j]), tuple(map(float, boxes[j])))
            )
    return sorted(detections, key=lambda d: d.confidence, reverse=True)


class FireDetector:
    """Loads models/best.onnx (+ metadata.json) once and runs predictions."""

    def __init__(self, model_path: str | Path, metadata_path: str | Path | None = None):
        self.model_path = Path(model_path)
        providers = [
            p
            for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
            if p in ort.get_available_providers()
        ]
        self.session = ort.InferenceSession(str(self.model_path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.input_size = int(self.session.get_inputs()[0].shape[2])
        self.metadata = self._load_metadata(metadata_path)
        self.class_names = {int(k): v for k, v in self.metadata["classes"].items()}
        self.conf_threshold = float(self.metadata.get("conf_threshold", 0.25))
        self.iou_threshold = float(self.metadata.get("iou_threshold", 0.45))

    @staticmethod
    def _load_metadata(path: str | Path | None) -> dict:
        if path and Path(path).exists():
            return json.loads(Path(path).read_text(encoding="utf-8"))
        return {"name": "firewatch-yolo", "classes": {0: "smoke", 1: "fire"}}

    @property
    def uses_gpu(self) -> bool:
        return "CUDAExecutionProvider" in self.session.get_providers()

    def predict(
        self, image: Image.Image, conf: float | None = None
    ) -> tuple[list[RawDetection], float]:
        """Return (detections, inference time in ms)."""
        image = image.convert("RGB")
        tensor, scale, pad = letterbox(image, self.input_size)
        start = time.perf_counter()
        output = self.session.run(None, {self.input_name: tensor})[0]
        elapsed_ms = (time.perf_counter() - start) * 1000
        detections = postprocess(
            output,
            conf if conf is not None else self.conf_threshold,
            self.iou_threshold,
            scale,
            pad,
            image.size,
        )
        return detections, elapsed_ms
