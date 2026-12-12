"""Export a registered model (default: @champion) from MLflow into models/.

Run this after moving @champion and before `docker build`. Docker and the
API only ever see models/champion.pt, never MLflow.

How to run:
    uv run python -m pet_classifier.export
"""

import argparse
import json
import logging
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import mlflow
import torch

from pet_classifier.model import load_checkpoint
from pet_classifier.registry import (
    MLFLOW_TRACKING_URI,
    MODEL_NAME,
    download_checkpoint,
    get_model_version,
)

logger = logging.getLogger(__name__)


def export_model(alias: str = "champion", output_dir: str | Path = "models") -> Path:
    """Copy the checkpoint of MODEL_NAME@alias to <output_dir>/<alias>.pt.

    Also writes <output_dir>/<alias>.json describing what was exported.
    Returns the path of the exported .pt.
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Get model details -> alias -> version -> run
    version = get_model_version(alias=alias)
    run = mlflow.get_run(version.run_id)
    logger.info(
        "Exporting %s@%s = v%s (run %s)",
        MODEL_NAME,
        alias,
        version.version,
        run.info.run_id,
    )

    # Only ship a model that has been evaluated (has test accuracy)
    test_acc = run.data.metrics.get("test_acc")
    if test_acc is None:
        raise ValueError(
            f"v{version.version} has no test_acc. Run: "
            f"uv run python -m pet_classifier.evaluate --model-version {version.version}"
        )

    # Download the run's frozen checkpoint, check it loads, copy it under models/champion.pt
    model_path = output_dir / f"{alias}.pt"
    with tempfile.TemporaryDirectory() as tmp:
        downloaded = download_checkpoint(run.info.run_id, tmp)
        # Load it once so a broken file fails here and not inside the container
        load_checkpoint(downloaded, torch.device("cpu"))
        shutil.copy(downloaded, model_path)

    # Record what is shipped
    info = {
        "model_name": MODEL_NAME,
        "alias": alias,
        "version": int(version.version),
        "run_id": run.info.run_id,
        "test_acc": test_acc,
        "best_val_acc": run.data.metrics.get("best_val_acc"),
        "exported_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    (output_dir / f"{alias}.json").write_text(json.dumps(info, indent=2))

    logger.info("Wrote %s and %s.json", model_path, alias)
    return model_path


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s"
    )

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--alias", default="champion", help=f"alias of '{MODEL_NAME}' to export"
    )
    parser.add_argument(
        "--output-dir", default="models", help="folder to write <alias>.pt/.json into"
    )
    args = parser.parse_args()

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    export_model(args.alias, args.output_dir)


if __name__ == "__main__":
    main()
