"""Dedicated FastAPI service for the unified LightGBM fraud pipeline.

This service is intentionally separate from ``api/app.py`` (the PyTorch/React
production API). It loads ``models/fraud_pipeline.joblib`` exactly once during
the lifespan startup event and exposes ``/predict`` and ``/batch-predict`` with
Pydantic validation. Training stays a standalone CLI command:

    python -m src.train_model

Run locally:

    uvicorn api.ml_api:app --reload --port 8001
"""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "fraud_pipeline.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"

# Loaded once on startup, reused for every request.
pipeline = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the persisted pipeline once when the server starts."""
    global pipeline
    if MODEL_PATH.exists():
        try:
            pipeline = joblib.load(MODEL_PATH)
            print(f"Loaded fraud pipeline from {MODEL_PATH}")
        except Exception as exc:  # pragma: no cover - defensive
            pipeline = None
            print(f"Failed to load fraud pipeline: {exc}")
    else:
        print(
            f"WARNING: pipeline artifact not found at {MODEL_PATH}. "
            "Train it with `python -m src.train_model`."
        )
    yield
    pipeline = None


app = FastAPI(
    title="Fraud Detection ML API",
    description=(
        "Serves the unified, leak-free LightGBM pipeline "
        "(imputation + one-hot + scaling + optional SMOTE + calibration)."
    ),
    version="3.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class Transaction(BaseModel):
    """A single raw transaction. Optional fields become NaN and are imputed."""

    transaction_amount: float = Field(..., gt=0, description="Amount in INR")
    transaction_time: int = Field(..., ge=0, le=86399, description="Seconds since midnight")
    location: str = Field(..., description="City / location")
    merchant_category: str = Field(..., description="Merchant category")
    account_age_days: int = Field(..., ge=0)
    transaction_count_24h: int = Field(..., ge=0)
    avg_transaction_amount: float = Field(..., gt=0)
    device_id: Optional[str] = Field("DEV001")

    # IP metadata (optional)
    ip_country: Optional[str] = None
    ip_is_vpn: Optional[bool] = None
    ip_is_proxy: Optional[bool] = None
    ip_login_count: Optional[int] = None
    ip_geo_distance_km: Optional[float] = None

    # Small-amount pattern context (optional)
    small_txn_count_6h: Optional[int] = None
    cumulative_amount_6h: Optional[float] = None
    same_merchant_count_1h: Optional[int] = None

    threshold: float = Field(0.5, ge=0.0, le=1.0)


class PredictionResponse(BaseModel):
    is_fraud: bool
    fraud_probability: float
    risk_level: str
    threshold: float
    model: str


class BatchPredictionRequest(BaseModel):
    transactions: List[Transaction] = Field(..., min_length=1)
    threshold: float = Field(0.5, ge=0.0, le=1.0)


class BatchPredictionItem(BaseModel):
    index: int
    is_fraud: bool
    fraud_probability: float
    risk_level: str


class BatchPredictionResponse(BaseModel):
    results: List[BatchPredictionItem]
    total: int
    flagged: int
    threshold: float
    model: str


def _json_safe(value):
    """Recursively replace NaN/Inf with None so responses are valid JSON."""
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, float):
        return value if value == value and value not in (float("inf"), float("-inf")) else None
    return value


def _risk_level(probability: float) -> str:
    if probability >= 0.7:
        return "HIGH"
    if probability >= 0.4:
        return "MEDIUM"
    return "LOW"


def _require_pipeline():
    if pipeline is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "Pipeline not loaded. Train it with `python -m src.train_model` "
                "and restart the API."
            ),
        )
    return pipeline


def _to_frame(transactions: List[Transaction]) -> pd.DataFrame:
    """Convert request models to a DataFrame aligned to the pipeline columns."""
    rows = []
    for txn in transactions:
        data = txn.model_dump() if hasattr(txn, "model_dump") else txn.dict()
        data.pop("threshold", None)
        rows.append(data)

    df = pd.DataFrame(rows)
    feature_columns = getattr(pipeline, "feature_columns", list(df.columns))
    for column in feature_columns:
        if column not in df.columns:
            df[column] = None
    return df[feature_columns]


@app.get("/")
def root():
    return {
        "message": "Fraud Detection ML API (LightGBM pipeline)",
        "version": "3.0.0",
        "pipeline_loaded": pipeline is not None,
        "endpoints": {
            "predict": "/predict",
            "batch_predict": "/batch-predict",
            "health": "/health",
            "metrics": "/metrics",
        },
    }


@app.get("/health")
def health():
    return {
        "status": "ok" if pipeline is not None else "degraded",
        "pipeline_loaded": pipeline is not None,
        "model_path": str(MODEL_PATH),
        "metrics_available": METRICS_PATH.exists(),
    }


@app.get("/metrics")
def metrics():
    if not METRICS_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="metrics.json not found. Train the pipeline first.",
        )
    import json

    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    return _json_safe(data)


@app.post("/predict", response_model=PredictionResponse)
def predict(transaction: Transaction):
    """Score one transaction."""
    _require_pipeline()
    frame = _to_frame([transaction])
    probability = float(pipeline.predict_proba(frame)[0])
    threshold = float(transaction.threshold)
    return PredictionResponse(
        is_fraud=probability >= threshold,
        fraud_probability=probability,
        risk_level=_risk_level(probability),
        threshold=threshold,
        model="lightgbm-calibrated",
    )


@app.post("/batch-predict", response_model=BatchPredictionResponse)
def batch_predict(request: BatchPredictionRequest):
    """Score many transactions in one call."""
    _require_pipeline()
    frame = _to_frame(request.transactions)
    probabilities = pipeline.predict_proba(frame)

    results = []
    for index, probability in enumerate(probabilities):
        probability = float(probability)
        results.append(
            BatchPredictionItem(
                index=index,
                is_fraud=probability >= request.threshold,
                fraud_probability=probability,
                risk_level=_risk_level(probability),
            )
        )

    flagged = sum(1 for item in results if item.is_fraud)
    return BatchPredictionResponse(
        results=results,
        total=len(results),
        flagged=flagged,
        threshold=float(request.threshold),
        model="lightgbm-calibrated",
    )
