import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, recall_score

from data_pipeline import DataPipeline

from enum import Enum
import os


class MlflowEnv(str, Enum):
    TRACKING_URI = "MLFLOW_TRACKING_URI"
    EXPERIMENT_NAME = "MLFLOW_EXPERIMENT_NAME"


def load_env() -> None:
    """Load `.env` if python-dotenv is available. No-op otherwise."""

    try:
        from dotenv import load_dotenv  # type: ignore

        load_dotenv()
    except Exception:
        return


def _get_env(key: MlflowEnv, default: str) -> str:
    value = os.getenv(key.value)
    if value is None:
        return default

    value = value.strip()
    return value or default


def train_model():
    load_env()

    mlflow.set_tracking_uri(
        _get_env(MlflowEnv.TRACKING_URI, "http://127.0.0.1:5000")
    )

    pipeline = DataPipeline()
    raw_csv = pipeline.api_to_raw()
    curated_csv = pipeline.raw_to_curated(raw_csv)
    df = pd.read_csv(curated_csv)

    X = df.drop("Churn", axis=1)
    y = df["Churn"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    mlflow.set_experiment(
        _get_env(MlflowEnv.EXPERIMENT_NAME, "Customer_Churn_Experiment")
    )

    with mlflow.start_run():
        n_estimators = 100
        max_depth = 10

        model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth)
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)

        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("recall", rec)

        mlflow.sklearn.log_model(model, "model")

        print(f"Modelo treinado com Acuracia: {acc:.2f}")


if __name__ == "__main__":
    train_model()