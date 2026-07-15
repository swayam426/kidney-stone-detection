"""Configuration loader for DeepStone."""

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"


def load_config(config_path: Path | None = None) -> dict[str, Any]:
    path = config_path or CONFIG_PATH
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_path(key: str, config: dict[str, Any] | None = None) -> Path:
    cfg = config or load_config()
    rel = cfg["dataset"][key]
    return PROJECT_ROOT / rel
