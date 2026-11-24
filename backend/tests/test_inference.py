"""Unit tests of the pre/post-processing (no ONNX model needed)."""

from __future__ import annotations

import numpy as np
from PIL import Image

from app.inference import letterbox, nms, postprocess


def test_letterbox_shape_and_padding():
    tensor, scale, pad = letterbox(Image.new("RGB", (1280, 640)), 640)
    assert tensor.shape == (1, 3, 640, 640)
    assert tensor.dtype == np.float32
    assert 0.0 <= tensor.min() and tensor.max() <= 1.0
    assert scale == 0.5
    assert pad == (0, 160)  # 1280x640 -> 640x320, centred vertically


def test_nms_removes_overlapping_boxes():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 10, 10], [50, 50, 60, 60]], dtype=np.float32)
    scores = np.array([0.9, 0.8, 0.7])
    assert sorted(nms(boxes, scores, iou_threshold=0.5)) == [0, 2]


def make_output(anchors: list[tuple[float, float, float, float, float, float]]) -> np.ndarray:
    """Build a fake YOLO output (1, 4 + 2 classes, n_anchors): cx, cy, w, h, smoke, fire."""
    return np.array(anchors, dtype=np.float32).T[None]


def test_postprocess_filters_and_rescales():
    output = make_output(
        [
            (320, 320, 100, 100, 0.90, 0.05),  # confident smoke
            (322, 321, 100, 100, 0.85, 0.05),  # duplicate -> removed by NMS
            (100, 100, 40, 40, 0.10, 0.80),  # confident fire
            (500, 500, 40, 40, 0.10, 0.10),  # below threshold -> dropped
        ]
    )
    dets = postprocess(output, 0.25, 0.45, scale=0.5, pad=(0, 0), original_size=(1280, 1280))
    assert [d.class_id for d in dets] == [0, 1]
    x1, y1, x2, y2 = dets[0].box
    assert (x1, y1, x2, y2) == (540.0, 540.0, 740.0, 740.0)  # back to original pixels


def test_postprocess_no_detection():
    output = make_output([(10, 10, 5, 5, 0.01, 0.02)])
    assert postprocess(output, 0.25, 0.45, 1.0, (0, 0), (640, 640)) == []
