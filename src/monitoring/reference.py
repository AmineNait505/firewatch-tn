"""Build the drift reference: what normal images look like for the production model.

Usage: python -m src.monitoring.reference
Reads images of the TRAIN split and writes models/production/drift_reference.json.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

from PIL import Image

from src.utils.paths import PROCESSED_DIR, load_params

sys.path.insert(0, str(Path(__file__).parents[2] / "backend"))
from app.inference import FireDetector  # noqa: E402  same code as the API: no train/serve skew
from app.monitoring import FEATURES, image_stats  # noqa: E402

PRODUCTION_DIR = Path("models/production")


def main() -> None:
    params = load_params("monitoring")
    images = sorted((PROCESSED_DIR / "train" / "images").iterdir())
    rng = random.Random(params["seed"])
    sample = rng.sample(images, min(params["reference_images"], len(images)))
    detector = FireDetector(PRODUCTION_DIR / "best.onnx", PRODUCTION_DIR / "metadata.json")

    features: dict[str, list[float]] = {name: [] for name in FEATURES}
    for path in sample:
        image = Image.open(path).convert("RGB")
        stats = image_stats(image)
        detections, _ = detector.predict(image)
        stats["confidence"] = max((d.confidence for d in detections), default=0.0)
        for name in FEATURES:
            features[name].append(round(stats[name], 4))

    keys = ("window", "min_samples", "psi_threshold", "ks_alpha", "drift_share_threshold")
    reference = {
        "model_version": detector.metadata["version"],
        "images": len(sample),
        "config": {k: params[k] for k in keys},
        "features": features,
    }
    out = PRODUCTION_DIR / "drift_reference.json"
    out.write_text(json.dumps(reference), encoding="utf-8")
    print(f"{out}: {len(sample)} images")


if __name__ == "__main__":
    main()
