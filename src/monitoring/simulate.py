"""DriftSimulator: send normal or degraded camera images to the running API.

Usage:
    python -m src.monitoring.simulate normal          # no drift expected
    python -m src.monitoring.simulate night --n 100   # drift expected
"""

from __future__ import annotations

import argparse
import io
import random
from pathlib import Path

import httpx
import numpy as np
from PIL import Image, ImageFilter

TEST_IMAGES = Path("data/processed/test/images")


def night(image: Image.Image) -> Image.Image:
    return image.point([round(255 * (v / 255) ** 2.5) for v in range(256)] * 3)


def fog(image: Image.Image) -> Image.Image:
    return Image.blend(image, Image.new("RGB", image.size, (200, 200, 205)), 0.6)


def sunset(image: Image.Image) -> Image.Image:
    pixels = np.asarray(image, dtype=np.float32) * np.array([1.25, 0.85, 0.5])
    return Image.fromarray(pixels.clip(0, 255).astype(np.uint8))


def low_quality(image: Image.Image) -> Image.Image:
    buffer = io.BytesIO()
    image.filter(ImageFilter.GaussianBlur(3)).save(buffer, format="JPEG", quality=15)
    return Image.open(io.BytesIO(buffer.getvalue())).convert("RGB")


SCENARIOS = {
    "normal": lambda image: image,
    "night": night,
    "fog": fog,
    "sunset": sunset,
    "low_quality": low_quality,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", choices=SCENARIOS)
    parser.add_argument("--n", type=int, default=100, help="number of images")
    parser.add_argument("--api", default="http://localhost:8000")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    images = sorted(TEST_IMAGES.iterdir())
    sample = random.Random(args.seed).sample(images, min(args.n, len(images)))
    alerts = 0
    with httpx.Client(base_url=args.api, timeout=60) as client:
        for path in sample:
            buffer = io.BytesIO()
            SCENARIOS[args.scenario](Image.open(path).convert("RGB")).save(buffer, "JPEG")
            files = {"file": (path.name, buffer.getvalue(), "image/jpeg")}
            response = client.post("/predict", files=files)
            response.raise_for_status()
            alerts += response.json()["alert"]
        report = client.get("/drift").raise_for_status().json()

    print(f"{args.scenario}: {len(sample)} images sent, {alerts} alerts")
    for name, f in report["features"].items():
        print(
            f"  {name:<11} mean {f['reference_mean']:>8.2f} -> {f['current_mean']:>8.2f}  "
            f"PSI={f['psi']:.3f}  KS p={f['ks_pvalue']:.4f}  {'DRIFT' if f['drifted'] else 'ok'}"
        )
    print(f"drift_share={report['drift_share']}  detected={report['drift_detected']}")


if __name__ == "__main__":
    main()
