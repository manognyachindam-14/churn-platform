import pytest
from fastapi.testclient import TestClient
from src.data import make_data
from src.features import add_features


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    import importlib, os
    d = tmp_path_factory.mktemp("m")
    os.environ["MODEL_DIR"] = str(d)
    import src.train as t, src.serve as s
    importlib.reload(t); importlib.reload(s)
    meta = t.train(experiment="test", tracking_uri=f"sqlite:///{d}/mlflow.db")
    return meta, s


def test_data_and_features():
    df = add_features(make_data(500))
    assert df.shape[0] == 500 and 0.1 < df.churn.mean() < 0.9
    assert {"charge_per_service", "lifetime_value"} <= set(df.columns)


def test_model_beats_chance(trained):
    meta, _ = trained
    assert meta["metrics"]["roc_auc"] > 0.75


def test_api(trained):
    _, s = trained
    c = TestClient(s.app)
    risky = {"tenure_months": 2, "monthly_charges": 110, "support_calls": 6, "num_services": 1,
             "late_payments": 4, "contract": "month-to-month", "internet_service": "fiber", "payment_method": "cheque"}
    safe = {**risky, "tenure_months": 60, "support_calls": 0, "late_payments": 0, "contract": "two-year", "num_services": 5}
    pr, ps = c.post("/predict", json=risky).json(), c.post("/predict", json=safe).json()
    assert pr["churn_probability"] > ps["churn_probability"]
    assert c.post("/predict", json={**risky, "tenure_months": -1}).status_code == 422
