"""Preprocessing package for receipt quality assessment and deskewing."""

from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "preprocessing.yaml"
REQUIRED_CONFIG_KEYS = ("blur_threshold", "target_width", "min_angle", "max_angle")


def load_preprocessing_config(config_path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load and validate preprocessing thresholds from YAML config."""
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Preprocessing config not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if not isinstance(config, dict):
        raise ValueError(f"Invalid preprocessing config format in {path}")

    missing = [key for key in REQUIRED_CONFIG_KEYS if key not in config]
    if missing:
        raise KeyError(f"Missing required keys in {path}: {missing}")

    return config
