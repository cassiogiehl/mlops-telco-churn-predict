from __future__ import annotations

from functools import lru_cache

import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

from .config import Config

app = FastAPI()


@lru_cache(maxsize=1)
def _load_model():
    cfg = Config.from_env()
    mlflow.set_tracking_uri(cfg.tracking_uri)
    return mlflow.sklearn.load_model(f"models:/{cfg.model_name}/Production")


class CustomerFeatures(BaseModel):
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float


class PredictionResult(BaseModel):
    churn: int
    churn_probability: float


@app.post("/predict", response_model=PredictionResult)
def predict(features: CustomerFeatures) -> PredictionResult:
    model = _load_model()

    df = pd.DataFrame([features.model_dump()])
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    df = pd.get_dummies(df)
    df = df.reindex(columns=model.feature_names_in_, fill_value=0)

    return PredictionResult(
        churn=int(model.predict(df)[0]),
        churn_probability=float(model.predict_proba(df)[0][1]),
    )

