from pathlib import Path

import pandas as pd


DEFAULT_FILENAME = "Telco-Customer-Churn.csv"


def api_to_raw(url: str, raw_dir: str | Path, filename: str = DEFAULT_FILENAME) -> Path:
    df = pd.read_csv(url)

    raw_path = Path(raw_dir)
    raw_path.mkdir(parents=True, exist_ok=True)
    file_path = raw_path / filename
    df.to_csv(file_path, index=False)

    return file_path

