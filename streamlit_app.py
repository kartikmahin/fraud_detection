"""Streamlit dashboard for the unified LightGBM fraud detection pipeline.

The UI never trains on import. Training is a standalone CLI command:

    python -m src.train_model

Predictions and batch scoring are sent to the FastAPI service in
``api/ml_api.py`` (configured through the ``API_URL`` environment variable),
with a local-pipeline fallback so the dashboard still works offline.
"""

import json
import os
import sys
from pathlib import Path

# --- Make the project root importable (streamlit_app.py lives at the root) ---
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8001").rstrip("/")
MODELS_DIR = PROJECT_ROOT / "models"
PIPELINE_PATH = MODELS_DIR / "fraud_pipeline.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"

LOCATIONS = [
    "Mumbai",
    "Delhi",
    "Bengaluru",
    "Hyderabad",
    "Chennai",
    "Kolkata",
    "Pune",
    "Ahmedabad",
]
MERCHANT_CATEGORIES = ["retail", "grocery", "restaurant", "gas", "online"]

st.set_page_config(page_title="Fraud Detection System", layout="wide")


# ---------------------------------------------------------------------------
# Data / model helpers
# ---------------------------------------------------------------------------
@st.cache_resource
def load_model_and_scaler():
    """Load the persisted unified pipeline once (joblib, not pickle)."""
    if not PIPELINE_PATH.exists():
        return None
    try:
        return joblib.load(PIPELINE_PATH)
    except Exception as exc:  # pragma: no cover - defensive
        st.error(f"Could not load pipeline artifact: {exc}")
        return None


@st.cache_data(ttl=15)
def api_health():
    """Return the API health payload, or None when the API is unreachable."""
    try:
        response = requests.get(f"{API_URL}/health", timeout=3)
        response.raise_for_status()
        return response.json()
    except Exception:
        return None


def load_metrics():
    if not METRICS_PATH.exists():
        return None
    try:
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def risk_level(probability):
    if probability >= 0.7:
        return "HIGH"
    if probability >= 0.4:
        return "MEDIUM"
    return "LOW"


def _align(pipeline, frame):
    """Align a raw dataframe to the pipeline's expected feature columns."""
    frame = frame.copy()
    for column in pipeline.feature_columns:
        if column not in frame.columns:
            frame[column] = None
    return frame[pipeline.feature_columns]


def local_predict(pipeline, payload):
    frame = _align(pipeline, pd.DataFrame([payload]))
    probability = float(pipeline.predict_proba(frame)[0])
    threshold = float(payload.get("threshold", 0.5))
    return {
        "is_fraud": probability >= threshold,
        "fraud_probability": probability,
        "risk_level": risk_level(probability),
        "threshold": threshold,
        "model": "local-lightgbm",
    }


def predict_transaction(payload):
    """Call the API; fall back to the local artifact if the API is down."""
    try:
        response = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
        response.raise_for_status()
        return response.json(), "api"
    except Exception:
        pipeline = load_model_and_scaler()
        if pipeline is None:
            raise RuntimeError(
                "The API is unreachable and no local pipeline artifact was found. "
                "Train it with `python -m src.train_model`."
            )
        return local_predict(pipeline, payload), "local"


def local_batch_predict(pipeline, frame, threshold):
    aligned = _align(pipeline, frame)
    probabilities = pipeline.predict_proba(aligned)
    result = frame.copy()
    result["fraud_probability"] = probabilities
    result["is_fraud"] = (probabilities >= threshold).astype(int)
    result["risk_level"] = [risk_level(p) for p in probabilities]
    return result


def batch_predict(frame, threshold):
    """Call /batch-predict; fall back to the local artifact if needed."""
    records = frame.to_dict(orient="records")
    try:
        response = requests.post(
            f"{API_URL}/batch-predict",
            json={"transactions": records, "threshold": threshold},
            timeout=120,
        )
        response.raise_for_status()
        payload = response.json()
        result = frame.copy()
        result["fraud_probability"] = [r["fraud_probability"] for r in payload["results"]]
        result["is_fraud"] = [int(r["is_fraud"]) for r in payload["results"]]
        result["risk_level"] = [r["risk_level"] for r in payload["results"]]
        return result, "api"
    except Exception:
        pipeline = load_model_and_scaler()
        if pipeline is None:
            raise RuntimeError(
                "The API is unreachable and no local pipeline artifact was found."
            )
        return local_batch_predict(pipeline, frame, threshold), "local"


def shap_explanation(pipeline, payload, max_display=12):
    """Build a SHAP Explanation for one transaction using the local tree model."""
    import shap

    frame = _align(pipeline, pd.DataFrame([payload]))
    transformed, feature_names = pipeline.transform(frame)
    tree = pipeline.get_tree_model()
    explainer = shap.TreeExplainer(tree)
    values = explainer.shap_values(transformed)

    if isinstance(values, list):
        values = values[1]
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[:, :, 1]

    base_value = explainer.expected_value
    if isinstance(base_value, (list, tuple, np.ndarray)):
        base_value = np.asarray(base_value).ravel()[-1]

    return shap.Explanation(
        values=values[0],
        base_values=float(base_value),
        data=transformed[0],
        feature_names=feature_names,
    )


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.title("Fraud Detection")
page = st.sidebar.radio(
    "Navigation",
    ["Home", "Make Prediction", "Batch Scoring", "Model Evaluation", "About"],
)

health = api_health()
pipeline_ready = PIPELINE_PATH.exists()
st.sidebar.markdown("---")
st.sidebar.caption("System status")
st.sidebar.write(f"API: {'online' if health else 'offline'}")
st.sidebar.write(f"Pipeline artifact: {'found' if pipeline_ready else 'missing'}")
st.sidebar.write(f"API URL: {API_URL}")


# ---------------------------------------------------------------------------
# Home
# ---------------------------------------------------------------------------
if page == "Home":
    st.title("Banking Fraud Detection System")
    st.markdown(
        """
        This dashboard scores banking transactions with a **leak-free LightGBM
        pipeline** (imputation, one-hot encoding, scaling, optional SMOTE and
        probability calibration), explains each score with **SHAP**, and
        supports **bulk CSV scoring**.
        """
    )

    metrics = load_metrics()
    if metrics:
        cols = st.columns(5)
        cols[0].metric("Precision", f"{metrics.get('precision', 0):.3f}")
        cols[1].metric("Recall", f"{metrics.get('recall', 0):.3f}")
        cols[2].metric("F1", f"{metrics.get('f1', 0):.3f}")
        cols[3].metric("ROC-AUC", f"{metrics.get('roc_auc', 0):.3f}")
        cols[4].metric("PR-AUC", f"{metrics.get('pr_auc', 0):.3f}")
    else:
        st.info(
            "No evaluation metrics found yet. Run `python -m src.train_model` "
            "to train the pipeline and generate `models/metrics.json`."
        )

    st.markdown("### How it works")
    st.markdown(
        """
        1. Raw transactions are split into train/test **before** any fitting.
        2. A single `ColumnTransformer` imputes missing values, one-hot encodes
           categoricals with `handle_unknown="ignore"`, and scales numerics.
        3. Optional SMOTE is fitted only inside training folds.
        4. LightGBM with `class_weight="balanced"` produces calibrated
           probabilities through `CalibratedClassifierCV`.
        5. The FastAPI service loads the artifact once and serves `/predict`
           and `/batch-predict`; Streamlit calls those endpoints.
        """
    )

    if not health:
        st.warning(
            f"The API at {API_URL} is not reachable. Start it with "
            "`uvicorn api.ml_api:app --port 8001`. The dashboard will fall back "
            "to the local artifact for predictions."
        )


# ---------------------------------------------------------------------------
# Make Prediction
# ---------------------------------------------------------------------------
elif page == "Make Prediction":
    st.header("Make a Fraud Prediction")

    if not pipeline_ready and not health:
        st.warning(
            "No trained pipeline found. Run `python -m src.train_model` first."
        )
        st.stop()

    with st.form("transaction_form"):
        col1, col2 = st.columns(2)
        with col1:
            transaction_amount = st.number_input(
                "Transaction Amount (INR)", min_value=0.01, value=250.0, step=10.0
            )
            hour = st.slider("Time of Day (Hour)", 0, 23, 12)
            location = st.selectbox("Location", LOCATIONS)
            merchant_category = st.selectbox(
                "Merchant Category", MERCHANT_CATEGORIES
            )
        with col2:
            account_age_days = st.number_input(
                "Account Age (days)", min_value=0, value=365, step=30
            )
            transaction_count_24h = st.number_input(
                "Transactions in Last 24h", min_value=0, value=3, step=1
            )
            avg_transaction_amount = st.number_input(
                "Average Transaction Amount (INR)",
                min_value=0.01,
                value=150.0,
                step=10.0,
            )
            device_id = st.text_input("Device ID", value="DEV001")

        with st.expander("IP metadata (optional)"):
            ip_country = st.text_input("IP Country", value="IN")
            ip_is_vpn = st.checkbox("VPN detected", value=False)
            ip_is_proxy = st.checkbox("Proxy detected", value=False)
            ip_login_count = st.number_input(
                "Accounts on this IP (24h)", min_value=0, value=1, step=1
            )
            ip_geo_distance_km = st.number_input(
                "Geo distance from registered city (km)",
                min_value=0.0,
                value=0.0,
                step=10.0,
            )

        with st.expander("Small-amount pattern context (optional)"):
            small_txn_count_6h = st.number_input(
                "Small transactions (< INR 200) in 6h",
                min_value=0,
                value=0,
                step=1,
            )
            cumulative_amount_6h = st.number_input(
                "Cumulative small amount in 6h (INR)",
                min_value=0.0,
                value=0.0,
                step=10.0,
            )
            same_merchant_count_1h = st.number_input(
                "Same merchant transactions in 1h",
                min_value=0,
                value=0,
                step=1,
            )

        threshold = st.slider(
            "Fraud Detection Threshold",
            0.0,
            1.0,
            0.5,
            0.05,
            help="Lower threshold catches more fraud but raises false alarms.",
        )
        submitted = st.form_submit_button("Predict Fraud", type="primary")

    if submitted:
        payload = {
            "transaction_amount": float(transaction_amount),
            "transaction_time": int(hour * 3600),
            "location": location,
            "device_id": device_id,
            "merchant_category": merchant_category,
            "account_age_days": int(account_age_days),
            "transaction_count_24h": int(transaction_count_24h),
            "avg_transaction_amount": float(avg_transaction_amount),
            "ip_country": ip_country,
            "ip_is_vpn": bool(ip_is_vpn),
            "ip_is_proxy": bool(ip_is_proxy),
            "ip_login_count": int(ip_login_count),
            "ip_geo_distance_km": float(ip_geo_distance_km),
            "small_txn_count_6h": int(small_txn_count_6h),
            "cumulative_amount_6h": float(cumulative_amount_6h),
            "same_merchant_count_1h": int(same_merchant_count_1h),
            "threshold": float(threshold),
        }

        try:
            result, source = predict_transaction(payload)
        except Exception as exc:
            st.error(str(exc))
            st.stop()

        st.divider()
        col1, col2, col3 = st.columns(3)
        col1.metric("Fraud Probability", f"{result['fraud_probability'] * 100:.1f}%")
        col2.metric("Risk Level", result["risk_level"])
        col3.metric("Decision", "FRAUD" if result["is_fraud"] else "LEGITIMATE")
        st.caption(f"Scored via {source} ({result.get('model', 'n/a')}).")

        if result["is_fraud"]:
            st.error(
                "This transaction is flagged as potentially fraudulent. "
                "Additional verification is recommended."
            )
        else:
            st.success("This transaction appears legitimate.")

        # --- SHAP explanation (local tree model) ---
        pipeline = load_model_and_scaler()
        if pipeline is not None:
            st.subheader("Why this score? (SHAP)")
            try:
                import matplotlib.pyplot as plt

                explanation = shap_explanation(pipeline, payload)
                fig = plt.figure()
                shap.plots.waterfall(explanation, max_display=12, show=False)
                st.pyplot(fig)
                plt.close(fig)
            except Exception as exc:
                st.info(f"SHAP explanation unavailable: {exc}")

            st.subheader("Top global feature importances")
            importances = pipeline.feature_importances()
            if importances:
                top = sorted(
                    importances.items(), key=lambda item: item[1], reverse=True
                )[:15]
                names = [name for name, _ in top][::-1]
                values = [value for _, value in top][::-1]
                bar = go.Figure(
                    go.Bar(x=values, y=names, orientation="h")
                )
                bar.update_layout(
                    height=420,
                    margin=dict(l=10, r=10, t=20, b=10),
                    xaxis_title="Importance",
                )
                st.plotly_chart(bar, use_container_width=True)
        else:
            st.info(
                "SHAP explanations need the local pipeline artifact. "
                "Run `python -m src.train_model` to enable them."
            )


# ---------------------------------------------------------------------------
# Batch Scoring
# ---------------------------------------------------------------------------
elif page == "Batch Scoring":
    st.header("Batch Scoring")
    st.markdown(
        "Upload a CSV of raw transactions. Required columns: "
        "`transaction_amount`, `transaction_time`, `location`, "
        "`merchant_category`, `account_age_days`, `transaction_count_24h`, "
        "`avg_transaction_amount`."
    )

    uploaded = st.file_uploader("Transactions CSV", type=["csv"])
    threshold = st.slider("Flagging threshold", 0.0, 1.0, 0.5, 0.05)

    if uploaded is not None:
        try:
            frame = pd.read_csv(uploaded)
        except Exception as exc:
            st.error(f"Could not read CSV: {exc}")
            st.stop()

        st.write(f"Loaded {len(frame):,} rows.")
        st.dataframe(frame.head(20), use_container_width=True)

        if st.button("Score batch", type="primary"):
            try:
                scored, source = batch_predict(frame, threshold)
            except Exception as exc:
                st.error(str(exc))
                st.stop()

            flagged = scored[scored["is_fraud"] == 1]
            st.success(
                f"Scored {len(scored):,} transactions via {source}. "
                f"{len(flagged):,} flagged at threshold {threshold:.2f}."
            )

            display_columns = [
                c
                for c in [
                    "transaction_id",
                    "transaction_amount",
                    "location",
                    "merchant_category",
                    "fraud_probability",
                    "risk_level",
                    "is_fraud",
                ]
                if c in scored.columns
            ]
            st.subheader("Flagged transactions")
            st.dataframe(flagged[display_columns], use_container_width=True)

            st.download_button(
                "Download flagged transactions (CSV)",
                data=flagged.to_csv(index=False).encode("utf-8"),
                file_name="flagged_transactions.csv",
                mime="text/csv",
            )
            st.download_button(
                "Download all scored transactions (CSV)",
                data=scored.to_csv(index=False).encode("utf-8"),
                file_name="scored_transactions.csv",
                mime="text/csv",
            )
    else:
        st.info("Upload a CSV to begin. A single-row example is shown below.")
        st.code(
            "transaction_amount,transaction_time,location,merchant_category,"
            "account_age_days,transaction_count_24h,avg_transaction_amount\n"
            "250,43200,Mumbai,retail,365,3,150",
            language="text",
        )


# ---------------------------------------------------------------------------
# Model Evaluation
# ---------------------------------------------------------------------------
elif page == "Model Evaluation":
    st.header("Model Evaluation")
    metrics = load_metrics()

    if not metrics:
        st.warning(
            "No `models/metrics.json` found. Run `python -m src.train_model` "
            "to generate real evaluation artifacts."
        )
    else:
        st.caption(
            f"Model: {metrics.get('model_name', 'n/a')} | "
            f"Threshold: {metrics.get('threshold', 0.5):.2f} | "
            f"Test rows: {metrics.get('support', 0):,}"
        )
        cols = st.columns(5)
        cols[0].metric("Precision", f"{metrics.get('precision', 0):.3f}")
        cols[1].metric("Recall", f"{metrics.get('recall', 0):.3f}")
        cols[2].metric("F1", f"{metrics.get('f1', 0):.3f}")
        cols[3].metric("ROC-AUC", f"{metrics.get('roc_auc', 0):.3f}")
        cols[4].metric("PR-AUC", f"{metrics.get('pr_auc', 0):.3f}")

        roc = metrics.get("roc_curve", {})
        pr = metrics.get("pr_curve", {})
        left, right = st.columns(2)

        with left:
            st.subheader("ROC Curve")
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=roc.get("fpr", []),
                    y=roc.get("tpr", []),
                    mode="lines",
                    name=f"ROC (AUC={metrics.get('roc_auc', 0):.3f})",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=[0, 1],
                    y=[0, 1],
                    mode="lines",
                    name="Random",
                    line=dict(dash="dash", color="gray"),
                )
            )
            fig.update_layout(
                xaxis_title="False Positive Rate",
                yaxis_title="True Positive Rate",
                height=380,
                margin=dict(l=10, r=10, t=30, b=10),
            )
            st.plotly_chart(fig, use_container_width=True)

        with right:
            st.subheader("Precision-Recall Curve")
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=pr.get("recall", []),
                    y=pr.get("precision", []),
                    mode="lines",
                    name=f"PR (AUC={metrics.get('pr_auc', 0):.3f})",
                )
            )
            fig.update_layout(
                xaxis_title="Recall",
                yaxis_title="Precision",
                height=380,
                margin=dict(l=10, r=10, t=30, b=10),
            )
            st.plotly_chart(fig, use_container_width=True)

        st.subheader("Confusion Matrix")
        cm = metrics.get("confusion_matrix", {})
        matrix = [[cm.get("tn", 0), cm.get("fp", 0)], [cm.get("fn", 0), cm.get("tp", 0)]]
        heat = go.Figure(
            go.Heatmap(
                z=matrix,
                x=["Predicted Legit", "Predicted Fraud"],
                y=["Actual Legit", "Actual Fraud"],
                text=matrix,
                texttemplate="%{text}",
                colorscale="Blues",
            )
        )
        heat.update_layout(height=320, margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(heat, use_container_width=True)

        st.subheader("Cost impact")
        st.markdown(
            "Adjust the business cost of each error type. The model's total "
            "error cost is `FN x missed-fraud cost + FP x false-alarm cost`."
        )
        cost_col1, cost_col2 = st.columns(2)
        missed_cost = cost_col1.slider(
            "Cost per missed fraud (FN), INR",
            0,
            100_000,
            5_000,
            500,
        )
        false_alarm_cost = cost_col2.slider(
            "Cost per false alarm (FP), INR",
            0,
            5_000,
            200,
            50,
        )
        fn = cm.get("fn", 0)
        fp = cm.get("fp", 0)
        tp = cm.get("tp", 0)
        total_cost = fn * missed_cost + fp * false_alarm_cost
        no_model_cost = (fn + tp) * missed_cost
        cost_cols = st.columns(3)
        cost_cols[0].metric("Total error cost", f"INR {total_cost:,}")
        cost_cols[1].metric("Cost with no model", f"INR {no_model_cost:,}")
        cost_cols[2].metric(
            "Net benefit", f"INR {no_model_cost - total_cost:,}"
        )

    st.divider()
    st.subheader("Retrain pipeline")
    st.caption(
        "Training runs the same leak-free pipeline used by the CLI "
        "(`python -m src.train_model`) and may take a few minutes."
    )
    if st.button("Retrain now"):
        Path("models").mkdir(parents=True, exist_ok=True)
        with st.spinner("Training the unified pipeline..."):
            try:
                from src.train_model import train_pipeline

                train_pipeline()
            except Exception as exc:
                st.error(f"Training failed: {exc}")
                st.stop()
        load_model_and_scaler.clear()
        st.success("Training complete. Reloading the dashboard.")
        st.rerun()


# ---------------------------------------------------------------------------
# About
# ---------------------------------------------------------------------------
elif page == "About":
    st.header("About This Project")
    st.markdown(
        """
        ### Unified, leak-free ML pipeline

        - **Split first**: train/test split with `stratify=y` happens before any
          preprocessing, so no test information leaks into training.
        - **Single pipeline**: imputation, `OneHotEncoder(handle_unknown="ignore")`,
          scaling, optional SMOTE and the classifier live in one object.
        - **LightGBM** with `class_weight="balanced"` handles class imbalance.
        - **Calibration**: `CalibratedClassifierCV` turns raw scores into usable
          probabilities.
        - **One artifact**: `models/fraud_pipeline.joblib`.
        - **Real metrics**: `models/metrics.json` stores precision, recall, F1,
          ROC-AUC, PR-AUC, confusion-matrix counts and ROC/PR curve arrays.

        ### Services

        | Component | Command | Port |
        |-----------|---------|------|
        | FastAPI ML API | `uvicorn api.ml_api:app --port 8001` | 8001 |
        | Streamlit UI | `streamlit run streamlit_app.py` | 8501 |
        | Training CLI | `python -m src.train_model` | - |

        ### Environment

        - `API_URL` configures the FastAPI base URL used by Streamlit
          (default `http://localhost:8001`).
        """
    )

    st.markdown("### Project structure")
    st.code(
        """fraud_detection_project/
|-- api/
|   |-- app.py            # PyTorch/React production API (unchanged)
|   `-- ml_api.py         # LightGBM pipeline API (/predict, /batch-predict)
|-- models/
|   |-- fraud_pipeline.joblib
|   `-- metrics.json
|-- src/
|   |-- preprocessing.py  # unified pipeline + legacy helpers
|   |-- train_model.py    # python -m src.train_model
|   `-- evaluate.py       # metrics.json artifacts
|-- tests/
|   |-- test_pipeline.py
|   `-- test_ml_api.py
|-- streamlit_app.py
|-- Dockerfile
`-- docker-compose.yml""",
        language="text",
    )
