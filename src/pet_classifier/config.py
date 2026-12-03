from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field


class TrainingConfig(BaseModel):
    # if an unknown key gets added e.g. weight_decay: 0.01
    # (which isn't supported as of now) it gets rejected
    model_config = ConfigDict(extra="forbid")

    data_dir: str
    output_path: str
    epochs: int = Field(gt=0)
    batch_size: int = Field(gt=0)
    lr: float = Field(gt=0)
    freeze_backbone: bool
    num_workers: int = Field(ge=0)
    seed: int


def load_config(config_path: str | Path) -> dict:
    """Read a YAML config file and return it as a dict"""

    config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(f"Config path not found at {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if config is None:
        raise ValueError(f"Config file {config_path} is empty")

    return TrainingConfig.model_validate(config)
