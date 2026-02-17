from pathlib import Path

import pandas as pd


DEFAULT_FILENAME = "Telco-Customer-Churn.csv"


def clean_telco_customer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop(["customerID"], axis=1)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    df["Churn"] = df["Churn"].apply(lambda x: 1 if x == "Yes" else 0)
    df = pd.get_dummies(df)

    return df


def raw_to_curated(raw_csv: str | Path, curated_dir: str | Path, filename: str = DEFAULT_FILENAME) -> Path:
    df = pd.read_csv(raw_csv)
    df = clean_telco_customer(df)

    curated_path = Path(curated_dir)
    curated_path.mkdir(parents=True, exist_ok=True)
    file_path = curated_path / filename
    df.to_csv(file_path, index=False)

    return file_path
