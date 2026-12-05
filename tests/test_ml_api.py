"""Tests for the FastAPI ML service (api/ml_api.py)."""

import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import api.ml_api as ml_api
from src.preprocessing import build_pipeline, get_feature_columns


def _make_df(n_rows=180, fraud_rate=0.2, seed=13):
    rng = np.random.default_rng(seed)
    n_fraud = max(10, int(n_rows * fraud_rate))
    n_legit = n_rows - n_fraud

    def block(n, fraud):
        return {
            "transaction_amount": rng.exponential(600 if fraud else 120, n).round(2),
            "transaction_time": rng.integers(0, 86400, n),
            "location": rng.choice(["Mumbai", "Delhi"], n),
            "device_id": rng.choice(["DEV001", "DEV002"], n),
            "merchant_category": rng.choice(["retail", "online"], n),
            "account_age_days": rng.integers(1, 3650, n),
            "transaction_count_24h": rng.integers(1, 40, n),
            "avg_transaction_amount": rng.exponential(150, n).round(2),
            "ip_country": rng.choice(["IN", "RU"], n),
            "ip_is_vpn": rng.integers(0, 2, n),
            "ip_is_proxy": rng.integers(0, 2, n),
            "ip_login_count": rng.integers(1, 8, n),
            "ip_geo_distance_km": rng.exponential(200, n).round(1),
            "small_txn_count_6h": rng.integers(0, 12, n),
            "cumulative_amount_6h": rng.exponential(300, n).round(2),
            "same_merchant_count_1h": rng.integers(0, 8, n),
            "is_fraud": int(fraud),
        }

    df = pd.concat(
        [pd.DataFrame(block(n_legit, False)), pd.DataFrame(block(n_fraud, True))],
        ignore_index=True,
    )
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory):
    df = _make_df()
    numeric, categorical = get_feature_columns(df)
    pipeline = build_pipeline(
        numeric,
        categorical,
        use_smote=False,
        calibrate=False,
        lgbm_params={"n_estimators": 15},
    )
    pipeline.fit(df[numeric + categorical], df["is_fraud"])

    model_dir = tmp_path_factory.mktemp("models")
    model_path = model_dir / "fraud_pipeline.joblib"
    pipeline.save(model_path)

    metrics_path = model_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps(
            {
                "precision": 0.9,
                "recall": 0.8,
                "f1": 0.85,
                "roc_auc": 0.95,
                "pr_auc": 0.9,
                "threshold": 0.5,
                "confusion_matrix": {"tn": 1, "fp": 1, "fn": 1, "tp": 1},
                "roc_curve": {"fpr": [0, 1], "tpr": [0, 1], "thresholds": [1, 0]},
                "pr_curve": {
                    "precision": [1, 0],
                    "recall": [0, 1],
                    "thresholds": [1, 0],
                },
            }
        ),
        encoding="utf-8",
    )
    return model_path, metrics_path


@pytest.fixture()
def client(artifacts, monkeypatch):
    model_path, metrics_path = artifacts
    monkeypatch.setattr(ml_api, "MODEL_PATH", model_path)
    monkeypatch.setattr(ml_api, "METRICS_PATH", metrics_path)
    monkeypatch.setattr(ml_api, "pipeline", None)
    with TestClient(ml_api.app) as test_client:
        yield test_client


def _payload(**overrides):
    base = {
        "transaction_amount": 250.0,
        "transaction_time": 43200,
        "location": "Mumbai",
        "merchant_category": "retail",
        "account_age_days": 365,
        "transaction_count_24h": 3,
        "avg_transaction_amount": 150.0,
        "device_id": "DEV001",
        "ip_country": "IN",
        "ip_is_vpn": False,
        "ip_is_proxy": False,
        "ip_login_count": 1,
        "ip_geo_distance_km": 10.0,
        "small_txn_count_6h": 1,
        "cumulative_amount_6h": 50.0,
        "same_merchant_count_1h": 1,
    }
    base.update(overrides)
    return base


def test_health_reports_pipeline_loaded(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["pipeline_loaded"] is True
    assert body["status"] == "ok"


def test_predict_returns_valid_schema(client):
    response = client.post("/predict", json=_payload())
    assert response.status_code == 200
    body = response.json()

    assert isinstance(body["is_fraud"], bool)
    assert 0.0 <= body["fraud_probability"] <= 1.0
    assert body["risk_level"] in {"LOW", "MEDIUM", "HIGH"}
    assert body["threshold"] == 0.5
    assert body["model"]


def test_predict_unseen_categories_does_not_crash(client):
    response = client.post(
        "/predict",
        json=_payload(
            location="Atlantis",
            merchant_category="crypto",
            device_id="UNSEEN_DEVICE",
            ip_country="ZZ",
        ),
    )
    assert response.status_code == 200
    assert 0.0 <= response.json()["fraud_probability"] <= 1.0


def test_predict_rejects_invalid_payload(client):
    response = client.post("/predict", json=_payload(transaction_amount=-10))
    assert response.status_code == 422


def test_batch_predict_returns_all_rows(client):
    payload = {
        "transactions": [_payload(), _payload(transaction_amount=9000), _payload()],
        "threshold": 0.5,
    }
    response = client.post("/batch-predict", json=payload)
    assert response.status_code == 200
    body = response.json()

    assert body["total"] == 3
    assert len(body["results"]) == 3
    assert body["flagged"] == sum(1 for r in body["results"] if r["is_fraud"])
    for item in body["results"]:
        assert 0.0 <= item["fraud_probability"] <= 1.0


def test_metrics_endpoint_returns_saved_metrics(client):
    response = client.get("/metrics")
    assert response.status_code == 200
    body = response.json()
    assert "precision" in body
    assert "roc_curve" in body


def test_predict_returns_503_when_pipeline_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(ml_api, "MODEL_PATH", tmp_path / "missing.joblib")
    monkeypatch.setattr(ml_api, "pipeline", None)
    with TestClient(ml_api.app) as test_client:
        response = test_client.post("/predict", json=_payload())
    assert response.status_code == 503
