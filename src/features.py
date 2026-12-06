"""Feature engineering + preprocessing shared by training and serving."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import CAT, NUM


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["charge_per_service"] = d.monthly_charges / d.num_services.clip(lower=1)
    d["calls_per_year"] = d.support_calls / (d.tenure_months.clip(lower=1) / 12)
    d["is_new_customer"] = (d.tenure_months < 12).astype(int)
    d["lifetime_value"] = np.log1p(d.tenure_months * d.monthly_charges)
    return d


ENGINEERED = ["charge_per_service", "calls_per_year", "is_new_customer", "lifetime_value"]
FEATURE_COLUMNS = NUM + CAT


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("num", StandardScaler(), NUM + ENGINEERED),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
    ])
