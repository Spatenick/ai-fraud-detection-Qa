from __future__ import annotations
from pydantic import BaseModel, Field

class PredictRequest(BaseModel):
    amount: float = Field(..., ge=0, le=100000)
    hour: int = Field(..., ge=0, le=23)
    account_age_days: int = Field(..., ge=0, le=3650)
    tx_count_24h: int = Field(..., ge=0, le=500)
    device: str
    country: str

class PredictResponse(BaseModel):
    fraud_probability: float
    label: str
