import pandas as pd

from data_pipeline import DataPipeline
from churn_trainer import train_and_log_churn_model
from settings import MlflowSettings, load_env


if __name__ == "__main__":
    load_env()
    mlflow_settings = MlflowSettings.from_env()

    pipeline = DataPipeline()
    raw_csv = pipeline.api_to_raw()
    curated_csv = pipeline.raw_to_curated(raw_csv)
    df = pd.read_csv(curated_csv)

    train_and_log_churn_model(df, mlflow_settings)
