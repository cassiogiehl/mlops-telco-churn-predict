from __future__ import annotations

import os
from dataclasses import dataclass
from enum import Enum


class EnvVar(str, Enum):
    MLFLOW_TRACKING_URI = "MLFLOW_TRACKING_URI"
    MLFLOW_EXPERIMENT_NAME = "MLFLOW_EXPERIMENT_NAME"


def load_env() -> None:
    """Load `.env` into environment if python-dotenv is installed.

    Keeps the project optional-dependency friendly: if `python-dotenv` isn't installed,
    this becomes a no-op.
    """

    try:
        from dotenv import load_dotenv  # type: ignore

        load_dotenv()
    except Exception:
        return


def _env(key: EnvVar, default: str) -> str:
    value = os.getenv(key.value)
    if value is None:
        return default
    value = value.strip()
    return value or default


@dataclass(frozen=True)
class MlflowSettings:
    tracking_uri: str = "http://127.0.0.1:5000"
    experiment_name: str = "Default_Experiment"

    @classmethod
    def from_env(cls) -> "MlflowSettings":
        return cls(
            tracking_uri=_env(EnvVar.MLFLOW_TRACKING_URI, cls.tracking_uri),
            experiment_name=_env(EnvVar.MLFLOW_EXPERIMENT_NAME, cls.experiment_name),
        )

