from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict

import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI, HTTPException

from api.schemas import CustomerFeatures, HealthResponse, PredictionResponse, Reason
from src.preprocessing import engineer_features

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "churn_model.joblib"

STATE: Dict[str, object] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if MODEL_PATH.exists():
        bundle = joblib.load(MODEL_PATH)
        STATE["bundle"] = bundle
        STATE["explainer"] = shap.TreeExplainer(bundle["model"])
    yield
    STATE.clear()


app = FastAPI(
    title="Churn Prediction API",
    version="1.0.0",
    lifespan=lifespan,
)


def _clean_name(name: str) -> str:
    return name.replace("cat__", "").replace("num__", "").replace("pass__", "")


def _featurize(payload: CustomerFeatures) -> np.ndarray:
    bundle = STATE.get("bundle")
    if bundle is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    df = pd.DataFrame([payload.model_dump()])
    df = engineer_features(df)
    return bundle["preprocessor"].transform(df)


@app.get("/")
def root():
    return {"name": "Churn Prediction API", "docs": "/docs"}


@app.get("/health", response_model=HealthResponse)
def health():
    bundle = STATE.get("bundle")
    if bundle is None:
        return HealthResponse(status="ok", model_loaded=False)
    metrics = bundle.get("metrics") or {}
    return HealthResponse(status="ok", model_loaded=True, roc_auc=metrics.get("roc_auc"))


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: CustomerFeatures):
    bundle = STATE.get("bundle")
    explainer = STATE.get("explainer")
    if bundle is None or explainer is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    X = _featurize(payload)
    prob = float(bundle["model"].predict_proba(X)[0, 1])

    shap_values = explainer.shap_values(X)
    if shap_values.ndim == 1:
        shap_values = shap_values.reshape(1, -1)
    contribs = shap_values[0]
    names = [_clean_name(n) for n in bundle["feature_names"]]

    order = np.argsort(contribs)[::-1]
    reasons = [
        Reason(feature=names[i], impact=float(contribs[i]))
        for i in order
        if contribs[i] > 0
    ][:3]

    return PredictionResponse(
        churn_probability=round(prob, 4),
        prediction="churn" if prob >= 0.5 else "stay",
        top_reasons=reasons,
    )
