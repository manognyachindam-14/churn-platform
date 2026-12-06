"""Train baseline + XGBoost, track both in MLflow, register the best as a joblib artifact."""
import json
import os
from pathlib import Path

import joblib
import mlflow
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from .data import TARGET, load_data
from .features import FEATURE_COLUMNS, add_features, build_preprocessor

MODEL_DIR = Path(os.getenv("MODEL_DIR", "models"))


def evaluate(pipe, X, y) -> dict:
    p = pipe.predict_proba(X)[:, 1]
    return {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "f1": f1_score(y, p >= 0.5)}


def train(experiment: str = "churn", tracking_uri: str | None = None) -> dict:
    mlflow.set_tracking_uri(tracking_uri or os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment(experiment)

    df = add_features(load_data())
    X, y = df.drop(columns=[TARGET]), df[TARGET]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)

    candidates = {
        "logreg": LogisticRegression(max_iter=1000),
        "xgboost": XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                                 colsample_bytree=0.8, eval_metric="logloss", random_state=0),
    }
    best_name, best_auc, best_pipe, results = None, -1.0, None, {}
    for name, clf in candidates.items():
        pipe = Pipeline([("prep", build_preprocessor()), ("clf", clf)])
        with mlflow.start_run(run_name=name):
            pipe.fit(Xtr, ytr)
            m = evaluate(pipe, Xte, yte)
            mlflow.log_params(clf.get_params())
            mlflow.log_metrics(m)
            results[name] = m
            if m["roc_auc"] > best_auc:
                best_name, best_auc, best_pipe = name, m["roc_auc"], pipe

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipe, MODEL_DIR / "model.joblib")
    meta = {"model": best_name, "metrics": results[best_name], "all": results}
    (MODEL_DIR / "metadata.json").write_text(json.dumps(meta, indent=2))
    return meta


if __name__ == "__main__":
    print(json.dumps(train(), indent=2))
