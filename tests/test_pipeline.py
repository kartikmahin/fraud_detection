"""Tests for the unified, leak-free LightGBM pipeline."""

import json

import numpy as np
import pandas as pd
import pytest

from src.preprocessing import (
    FraudPipeline,
    build_pipeline,
    get_feature_columns,
    load_pipeline,
)


def _make_dataset(n_rows=240, fraud_rate=0.15, seed=7):
    """Small synthetic dataset with the same schema as the real dataset."""
    rng = np.random.default_rng(seed)
    n_fraud = max(10, int(n_rows * fraud_rate))
    n_legit = n_rows - n_fraud

    def block(n, fraud):
        return {
            "transaction_amount": rng.exponential(600 if fraud else 120, n).round(2),
            "transaction_time": rng.integers(0, 86400, n),
            "location": rng.choice(["Mumbai", "Delhi", "Bengaluru"], n),
            "device_id": rng.choice(["DEV001", "DEV002", "DEV003"], n),
            "merchant_category": rng.choice(["retail", "grocery", "online"], n),
            "account_age_days": rng.integers(1, 3650, n),
            "transaction_count_24h": rng.integers(1, 40, n),
            "avg_transaction_amount": rng.exponential(150, n).round(2),
            "ip_country": rng.choice(["IN", "IN", "RU"], n),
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
        [
            pd.DataFrame(block(n_legit, False)),
            pd.DataFrame(block(n_fraud, True)),
        ],
        ignore_index=True,
    )
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


@pytest.fixture(scope="module")
def fitted_pipeline():
    df = _make_dataset()
    numeric, categorical = get_feature_columns(df)
    pipeline = build_pipeline(
        numeric,
        categorical,
        use_smote=False,
        calibrate=False,
        lgbm_params={"n_estimators": 25},
    )
    pipeline.fit(df[numeric + categorical], df["is_fraud"])
    return pipeline, df, numeric, categorical


def test_get_feature_columns_excludes_ids_and_target():
    df = _make_dataset(60)
    numeric, categorical = get_feature_columns(df)
    assert "transaction_id" not in numeric + categorical
    assert "is_fraud" not in numeric + categorical
    assert "fraud_type" not in numeric + categorical
    assert "location" in categorical
    assert "transaction_amount" in numeric


def test_probabilities_are_in_range(fitted_pipeline):
    pipeline, df, numeric, categorical = fitted_pipeline
    probabilities = pipeline.predict_proba(df[numeric + categorical])
    assert probabilities.shape[0] == len(df)
    assert np.all(probabilities >= 0.0)
    assert np.all(probabilities <= 1.0)


def test_unseen_categories_do_not_crash(fitted_pipeline):
    pipeline, df, numeric, categorical = fitted_pipeline
    unseen = df[numeric + categorical].head(3).copy()
    unseen["location"] = "Atlantis"
    unseen["merchant_category"] = "crypto"
    unseen["device_id"] = "BRAND_NEW_DEVICE"
    unseen["ip_country"] = "ZZ"

    probabilities = pipeline.predict_proba(unseen)
    assert probabilities.shape[0] == 3
    assert np.all(probabilities >= 0.0)
    assert np.all(probabilities <= 1.0)


def test_save_and_load_roundtrip(fitted_pipeline, tmp_path):
    pipeline, df, numeric, categorical = fitted_pipeline
    path = tmp_path / "fraud_pipeline.joblib"
    pipeline.save(path)
    assert path.exists()

    loaded = load_pipeline(path)
    assert isinstance(loaded, FraudPipeline)
    original = pipeline.predict_proba(df[numeric + categorical])
    restored = loaded.predict_proba(df[numeric + categorical])
    assert np.allclose(original, restored)


def test_smote_pipeline_fits_and_stays_in_range():
    df = _make_dataset(n_rows=200, fraud_rate=0.2)
    numeric, categorical = get_feature_columns(df)
    pipeline = build_pipeline(
        numeric,
        categorical,
        use_smote=True,
        calibrate=False,
        lgbm_params={"n_estimators": 15},
    )
    pipeline.fit(df[numeric + categorical], df["is_fraud"])
    probabilities = pipeline.predict_proba(df[numeric + categorical])
    assert np.all(probabilities >= 0.0)
    assert np.all(probabilities <= 1.0)


def test_calibrated_pipeline_probabilities_in_range():
    df = _make_dataset(n_rows=300, fraud_rate=0.2)
    numeric, categorical = get_feature_columns(df)
    pipeline = build_pipeline(
        numeric,
        categorical,
        use_smote=False,
        calibrate=True,
        cv=2,
        lgbm_params={"n_estimators": 15},
    )
    pipeline.fit(df[numeric + categorical], df["is_fraud"])
    probabilities = pipeline.predict_proba(df[numeric + categorical])
    assert np.all(probabilities >= 0.0)
    assert np.all(probabilities <= 1.0)


def test_transform_returns_names_and_matrix(fitted_pipeline):
    pipeline, df, numeric, categorical = fitted_pipeline
    transformed, names = pipeline.transform(df[numeric + categorical].head(2))
    assert transformed.shape[0] == 2
    assert transformed.shape[1] == len(names)
    assert len(names) > 0


def test_save_evaluation_artifacts_writes_json(tmp_path):
    from src.evaluate import save_evaluation_artifacts

    y_true = np.array([0, 0, 0, 1, 1, 0, 1, 0, 0, 1])
    y_proba = np.array([0.1, 0.2, 0.3, 0.8, 0.9, 0.4, 0.7, 0.2, 0.1, 0.6])
    out = tmp_path / "metrics.json"

    metrics = save_evaluation_artifacts(
        y_true, y_proba, out_path=out, model_name="test-model"
    )

    assert out.exists()
    with open(out, "r", encoding="utf-8") as f:
        saved = json.load(f)

    for key in (
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "pr_auc",
        "confusion_matrix",
        "roc_curve",
        "pr_curve",
    ):
        assert key in saved
    assert set(saved["confusion_matrix"]) == {"tn", "fp", "fn", "tp"}
    assert 0.0 <= metrics["roc_auc"] <= 1.0
