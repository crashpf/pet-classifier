"""Find registered model versions in MLflow and download their checkpoints.

Callers must call mlflow.set_tracking_uri(MLFLOW_TRACKING_URI) first.
"""

import os
from pathlib import Path

import mlflow
from mlflow.entities.model_registry import ModelVersion

MODEL_NAME = "pet-classifier"
CHECKPOINT_DIR = "checkpoint"  # artifact folder that train.py logs the .pt into
MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")


def get_model_version(
    version: int | None = None, alias: str | None = None
) -> ModelVersion:
    """Look up and fetch a registered version by number OR alias

    Examples:
        get_model_version(version=2) # specific version
        get_model_version(alias="champion") # whichever version holds the alias (e.g. champion, challenger)
    """

    if (version is None) == (alias is None):
        raise ValueError("Pass either version or alias as an argument")

    client = mlflow.MlflowClient()
    if alias is not None:
        return client.get_model_version_by_alias(MODEL_NAME, alias)
    else:
        return client.get_model_version(MODEL_NAME, str(version))


def download_checkpoint(run_id: str, dst_dir: str | Path) -> Path:
    """Download the .pt that this run logged and return its local path."""

    # The file name depends on the run's config so read it from the logged params
    run = mlflow.get_run(run_id)
    filename = Path(run.data.params["output_path"]).name

    # MLflow refuses to download into a folder that doesn't exist
    dst_dir = Path(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    local_path = mlflow.artifacts.download_artifacts(
        run_id=run_id,
        artifact_path=f"{CHECKPOINT_DIR}/{filename}",
        dst_path=str(dst_dir),
    )
    return Path(local_path)
