from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.api import app, _load_model

SAMPLE_CUSTOMER = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 1,
    "PhoneService": "No",
    "MultipleLines": "No phone service",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 29.85,
    "TotalCharges": 29.85,
}


@pytest.fixture
def client():
    mock_model = MagicMock()
    mock_model.predict.return_value = np.array([1])
    mock_model.predict_proba.return_value = np.array([[0.3, 0.7]])
    mock_model.feature_names_in_ = np.array([])

    _load_model.cache_clear()
    with patch("src.api._load_model", return_value=mock_model):
        yield TestClient(app)


def test_predict_returns_churn_and_probability(client):
    response = client.post("/predict", json=SAMPLE_CUSTOMER)

    assert response.status_code == 200
    body = response.json()
    assert body["churn"] == 1
    assert body["churn_probability"] == pytest.approx(0.7)

