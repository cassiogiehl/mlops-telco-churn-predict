import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, recall_score
from sklearn.model_selection import train_test_split

from settings import MlflowSettings


def train_and_log_churn_model(df: pd.DataFrame, settings: MlflowSettings) -> None:
    """Train and log a churn model to MLflow."""

    if "Churn" not in df.columns:
        raise ValueError("Expected target column 'Churn' in dataframe")

    X = df.drop("Churn", axis=1)
    y = df["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    mlflow.set_tracking_uri(settings.tracking_uri)
    mlflow.set_experiment(settings.experiment_name)

    with mlflow.start_run():
        n_estimators = 50
        max_depth = 25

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

