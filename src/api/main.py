from __future__ import annotations
import time
import logging
from fastapi import FastAPI, HTTPException

from src.logging_config import setup_logging
from src.settings import settings
from src.api.models import PredictRequest, PredictResponse
from src.ml.predict_torch import load_bundle, predict_proba

logger = logging.getLogger("api")

app = FastAPI(title="AI Fraud QA API", version="1.0.0")

_model = None
_prep = None

@app.on_event("startup")
def _startup() -> None:
    setup_logging()
    global _model, _prep
    try:
        _model, _prep = load_bundle(settings.artifacts_dir)
        logger.info("PyTorch model loaded from %s", settings.artifacts_dir)
    except Exception as e:
        logger.error("Failed to load model bundle: %s", e)
        _model, _prep = None, None

@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": _model is not None and _prep is not None}

@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    if _model is None or _prep is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Train model first.")
    start = time.perf_counter()
    p = predict_proba(_model, _prep, req.model_dump())
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    label = "fraud" if p >= 0.5 else "legit"
    logger.info("predict latency_ms=%.2f proba=%.3f label=%s", elapsed_ms, p, label)
    return PredictResponse(fraud_probability=p, label=label)
