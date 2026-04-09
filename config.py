from __future__ import annotations

import dataclasses
import os
from pathlib import Path

import yaml


def load_config(config_path: str | Path = "config.yaml") -> dict:
    with Path(config_path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@dataclasses.dataclass
class Config:
    """Application settings. Add a new field + the matching os.getenv line in from_env."""

    tracking_uri: str = "http://127.0.0.1:5000"
    experiment_name: str = "Customer_Churn_Experiment"
    model_name: str = "CustomerChurnModel"

    @classmethod
    def from_env(cls) -> Config:
        """Instantiate Config reading values from environment variables (with fallback to defaults)."""
        try:
            from dotenv import load_dotenv  # type: ignore
            load_dotenv()
        except Exception:
            pass

        def _get(env_var: str, default: str) -> str:
            return (os.getenv(env_var) or default).strip() or default

        return cls(
            tracking_uri=_get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"),
            experiment_name=_get("MLFLOW_EXPERIMENT_NAME", "Customer_Churn_Experiment"),
            model_name=_get("MLFLOW_MODEL_NAME", "CustomerChurnModel"),
        )


