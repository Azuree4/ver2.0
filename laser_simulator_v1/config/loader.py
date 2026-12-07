from __future__ import annotations
from pathlib import Path
from typing import Any
import yaml

CONFIG_PATH = Path(__file__).resolve().with_name("app_config.yaml")

def load_config(path: str | Path = CONFIG_PATH) -> dict[str, Any]:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as stream:
        data = yaml.safe_load(stream) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config root must be a mapping: {config_path}")
    return data

