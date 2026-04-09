from __future__ import annotations

import pandas as pd
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, recall_score
from sklearn.model_selection import train_test_split

from .config import Config

_TAG_KEY = "environment"
_TAG_PRODUCTION = "production"


def _get_production_accuracy(client: MlflowClient, model_name: str) -> float | None:
    """Return the accuracy of the current Production model, or None if there is none."""
    try:
        versions = client.get_latest_versions(model_name, stages=["Production"])
    except Exception:
        return None

    if not versions:
        return None

    run = client.get_run(versions[0].run_id)
    return run.data.metrics.get("accuracy")


def _remove_production_tag(client: MlflowClient, model_name: str) -> None:
    """Remove the production tag from any version that currently carries it."""
    try:
        versions = client.get_latest_versions(model_name, stages=["Production"])
        for v in versions:
            client.delete_model_version_tag(model_name, v.version, _TAG_KEY)
    except Exception:
        pass


def _promote_to_production(
    client: MlflowClient, model_name: str, run_id: str, new_accuracy: float
) -> None:
    """Register the model from *run_id* and promote it to Production only if
    *new_accuracy* beats the current Production model.

    Any existing Production version is automatically archived on promotion and
    its 'environment' tag is removed. The new Production version receives the
    tag environment=production.
    """
    current_acc = _get_production_accuracy(client, model_name)

    if current_acc is not None:
        print(
            f"Acuracia atual em Production: {current_acc:.4f} | "
            f"Nova acuracia: {new_accuracy:.4f}"
        )
        if new_accuracy <= current_acc:
            print(
                f"Novo modelo NÃO promovido — acuracia ({new_accuracy:.4f}) "
                f"não supera o modelo em Production ({current_acc:.4f})."
            )
            mlflow.register_model(f"runs:/{run_id}/model", model_name)
            return

    _remove_production_tag(client, model_name)

    model_uri = f"runs:/{run_id}/model"
    print(f"Registrando modelo '{model_name}' no Model Registry...")
    mv = mlflow.register_model(model_uri, model_name)

    client.transition_model_version_stage(
        name=model_name,
        version=mv.version,
        stage="Production",
        archive_existing_versions=True,
    )

    client.set_model_version_tag(model_name, mv.version, _TAG_KEY, _TAG_PRODUCTION)

    print(
        f"✅ Modelo '{model_name}' v{mv.version} promovido para Production "
        f"(acuracia: {new_accuracy:.4f}) com tag [{_TAG_KEY}={_TAG_PRODUCTION}]. "
        f"Carregue com: mlflow.sklearn.load_model('models:/{model_name}/Production')"
    )


def train_model(curated_csv: str, n_estimators: int = 100, max_depth: int = 10) -> None:
    cfg = Config.from_env()

    mlflow.set_tracking_uri(cfg.tracking_uri)
    mlflow.set_experiment(cfg.experiment_name)
    client = MlflowClient(tracking_uri=cfg.tracking_uri)

    df = pd.read_csv(curated_csv)

    X = df.drop("Churn", axis=1)
    y = df["Churn"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print(f"\n{'='*60}")
    print(f"Treinando: n_estimators={n_estimators}, max_depth={max_depth}")
    print(f"{'='*60}")

    with mlflow.start_run() as run:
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

        print(f"Acuracia: {acc:.4f} | Recall: {rec:.4f}")
        run_id = run.info.run_id

    _promote_to_production(client, cfg.model_name, run_id, acc)

