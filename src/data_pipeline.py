from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import load_config

_FILENAME = "Telco-Customer-Churn.csv"


class DataPipeline:
    def __init__(self, config_path: str = "config.yaml") -> None:
        self.config = load_config(config_path)

    def api_to_raw(self) -> str:
        cfg = self.config["jobs"]["api_to_raw"]
        raw_path = Path(cfg["raw_path"])
        raw_path.mkdir(parents=True, exist_ok=True)
        file_path = raw_path / _FILENAME
        pd.read_csv(cfg["url"]).to_csv(file_path, index=False)
        return str(file_path)

    def raw_to_curated(self, raw_csv: str) -> str:
        cfg = self.config["jobs"]["raw_to_curated"]
        curated_path = Path(cfg["curated_path"])
        curated_path.mkdir(parents=True, exist_ok=True)
        file_path = curated_path / _FILENAME
        self._clean(pd.read_csv(raw_csv)).to_csv(file_path, index=False)
        return str(file_path)

    @staticmethod
    def _clean(df: pd.DataFrame) -> pd.DataFrame:
        df = df.drop(["customerID"], axis=1)
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
        df["Churn"] = df["Churn"].apply(lambda x: 1 if x == "Yes" else 0)
        return pd.get_dummies(df)
