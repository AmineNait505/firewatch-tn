"""Compare FP32, FP16 and INT8 versions of models/best.onnx: size, CPU latency, accuracy.

Usage: python -m src.models.quantize      (after src.models.evaluate)
Outputs: models/best_fp16.onnx, models/best_int8.onnx, reports/quantization.json

INT8 is static quantization: the value ranges are measured on TRAIN images. The accuracy
is compared on VAL, because the result is used to choose which file to deploy.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import onnx
from onnxruntime.quantization import CalibrationDataReader, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process
from onnxruntime.transformers.float16 import convert_float_to_float16
from PIL import Image
from ultralytics import YOLO

from src.models.evaluate import onnx_latency_ms
from src.utils.paths import PROCESSED_DIR, load_params, runtime_data_yaml

FP32 = Path("models/best.onnx")
FP16 = Path("models/best_fp16.onnx")
INT8 = Path("models/best_int8.onnx")
REPORT = Path("reports/quantization.json")


def preprocess(path: Path, size: int) -> np.ndarray:
    """Same letterbox as the API: keep the aspect ratio, pad with grey, scale to [0, 1]."""
    image = Image.open(path).convert("RGB")
    scale = size / max(image.size)
    image = image.resize((round(image.width * scale), round(image.height * scale)), Image.BILINEAR)
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    canvas.paste(image, ((size - image.width) // 2, (size - image.height) // 2))
    return np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0


class TrainImages(CalibrationDataReader):
    def __init__(self, input_name: str, size: int, count: int, seed: int):
        images = sorted((PROCESSED_DIR / "train" / "images").iterdir())
        chosen = random.Random(seed).sample(images, min(count, len(images)))
        self.batches = ({input_name: preprocess(p, size)} for p in chosen)

    def get_next(self) -> dict | None:
        return next(self.batches, None)


def head_nodes(model: onnx.ModelProto) -> list[str]:
    """Nodes of the detection head (last YOLO block), kept in float.

    Its output mixes box coordinates (0-640) and scores (0-1) in one tensor: a single INT8
    scale would round every score to 0.
    """
    blocks = [n.name.split("/")[1] for n in model.graph.node if n.name.startswith("/model.")]
    last = max(blocks, key=lambda b: int(b.split(".")[1]))
    return [n.name for n in model.graph.node if n.name.startswith(f"/{last}/")]


def export_fp16() -> None:
    model = convert_float_to_float16(onnx.load(str(FP32)), keep_io_types=True)
    onnx.save(model, str(FP16))


def export_int8(size: int, count: int, seed: int) -> None:
    prepared = Path("runs/best_prepared.onnx")
    prepared.parent.mkdir(exist_ok=True)
    quant_pre_process(str(FP32), str(prepared), skip_symbolic_shape=True)
    model = onnx.load(str(prepared))
    quantize_static(
        str(prepared),
        str(INT8),
        TrainImages(model.graph.input[0].name, size, count, seed),
        per_channel=True,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        nodes_to_exclude=head_nodes(model),
    )
    # Ultralytics reads the class names and image size from the metadata when it validates.
    quantized = onnx.load(str(INT8))
    del quantized.metadata_props[:]
    quantized.metadata_props.extend(onnx.load(str(FP32)).metadata_props)
    onnx.save(quantized, str(INT8))


def val_subset_yaml(max_images: int, seed: int) -> str:
    """Dataset file whose val split is a seeded random subset (ONNX validation is slow on CPU)."""
    images = sorted((PROCESSED_DIR / "val" / "images").iterdir())
    subset = sorted(random.Random(seed).sample(images, min(max_images, len(images))))
    listing = Path("runs/val_subset.txt")
    base = Path(runtime_data_yaml())
    listing.write_text("\n".join(str(p.resolve()) for p in subset), encoding="utf-8")
    text = base.read_text(encoding="utf-8").replace("val: val/images", f"val: {listing.resolve()}")
    out = base.with_name("data.quantize.yaml")
    out.write_text(text, encoding="utf-8")
    return str(out)


def main() -> None:
    params = load_params("quantize")
    seed = load_params("prepare")["seed"]
    size = onnx.load(str(FP32)).graph.input[0].type.tensor_type.shape.dim[2].dim_value
    export_fp16()
    export_int8(size, params["calibration_images"], seed)

    data = val_subset_yaml(params["max_images"], seed)
    report = {}
    for name, path in {"fp32": FP32, "fp16": FP16, "int8": INT8}.items():
        result = YOLO(str(path), task="detect").val(
            data=data,
            split="val",
            imgsz=size,
            batch=1,
            device="cpu",
            project=str(Path("runs").resolve()),
            name=f"quantize-{name}",
            exist_ok=True,
            plots=False,
            verbose=False,
        )
        report[name] = {
            "size_mb": round(path.stat().st_size / 1e6, 2),
            "cpu_latency_ms": round(onnx_latency_ms(path, size), 2),
            "val_mAP50": float(result.box.map50),
            "val_mAP50-95": float(result.box.map),
            "val_recall": float(result.box.mr),
        }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
