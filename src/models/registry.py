"""Model Registry helpers. MLflow recommends aliases; stages are kept because they are visible
as Staging / Production in the interface."""

from __future__ import annotations

import warnings

from mlflow import MlflowClient

REGISTERED_NAME = "firewatch-yolo"


def set_status(version: str, status: str) -> None:
    """status: "Staging" or "Production". The previous Production version is archived."""
    client = MlflowClient()
    client.set_registered_model_alias(REGISTERED_NAME, status.lower(), version)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        client.transition_model_version_stage(
            REGISTERED_NAME, version, status, archive_existing_versions=status == "Production"
        )
