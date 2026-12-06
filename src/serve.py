import json
import os
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .features import add_features

MODEL_DIR = Path(os.getenv("MODEL_DIR", "models"))
app = FastAPI(title="Churn Prediction API")
_state: dict = {}


def _load():
    if "model" not in _state:
        path = MODEL_DIR / "model.joblib"
        if not path.exists():
            raise HTTPException(503, "model not trained; run `python -m src.train`")
        _state["model"] = joblib.load(path)
        meta = MODEL_DIR / "metadata.json"
        _state["meta"] = json.loads(meta.read_text()) if meta.exists() else {}
    return _state["model"]


class Customer(BaseModel):
    tenure_months: int = Field(ge=0, le=120)
    monthly_charges: float = Field(ge=0)
    support_calls: int = Field(ge=0)
    num_services: int = Field(ge=1, le=10)
    late_payments: int = Field(ge=0)
    contract: str
    internet_service: str
    payment_method: str


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in _state}


@app.get("/model")
def model_info():
    _load()
    return _state["meta"]


@app.post("/predict")
def predict(c: Customer):
    model = _load()
    df = add_features(pd.DataFrame([c.model_dump()]))
    p = float(model.predict_proba(df)[0, 1])
    band = "high" if p >= 0.7 else "medium" if p >= 0.4 else "low"
    return {"churn_probability": round(p, 4), "risk": band}
