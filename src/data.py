"""Synthetic telecom-style churn data (swap in a real CSV via CHURN_CSV)."""
import os
import numpy as np
import pandas as pd

CAT = ["contract", "internet_service", "payment_method"]
NUM = ["tenure_months", "monthly_charges", "support_calls", "num_services", "late_payments"]
TARGET = "churn"


def make_data(n: int = 6000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "tenure_months": rng.integers(1, 72, n),
        "monthly_charges": rng.normal(70, 25, n).clip(20, 140).round(2),
        "support_calls": rng.poisson(1.5, n),
        "num_services": rng.integers(1, 7, n),
        "late_payments": rng.poisson(0.7, n),
        "contract": rng.choice(["month-to-month", "one-year", "two-year"], n, p=[.55, .25, .20]),
        "internet_service": rng.choice(["fiber", "dsl", "none"], n, p=[.45, .40, .15]),
        "payment_method": rng.choice(["card", "bank", "cheque", "wallet"], n),
    })
    z = (-1.0 - 0.045 * df.tenure_months + 0.018 * df.monthly_charges + 0.35 * df.support_calls
         + 0.45 * df.late_payments - 0.15 * df.num_services
         + df.contract.map({"month-to-month": 1.2, "one-year": 0.0, "two-year": -1.0})
         + (df.internet_service == "fiber") * 0.4 + rng.normal(0, 0.7, n))
    df[TARGET] = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return df


def load_data() -> pd.DataFrame:
    path = os.getenv("CHURN_CSV")
    return pd.read_csv(path) if path else make_data()
