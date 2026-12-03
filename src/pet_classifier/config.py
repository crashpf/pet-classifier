from pathlib import Path

import yaml


def load_config(config_path: str | Path) -> dict:
    """Read a YAML config file and return it as a dict"""

    config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(
            f"Config path not found at {config_path}"
        )

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if config is None:
        raise ValueError(
            f"Config file {config_path} is empty"
        )
    
    return config