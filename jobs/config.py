from pathlib import Path

import yaml


def load_config(config_path: str | Path = "config.yaml") -> dict:
    with Path(config_path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)

