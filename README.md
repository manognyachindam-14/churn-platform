# Customer Churn Prediction Platform

```
Features -> Model + MLflow -> Live prediction (FastAPI) -> Docker
```
- `src/data.py`     synthetic data generator (set `CHURN_CSV=path` for real data, target column `churn`)
- `src/features.py` engineered features + preprocessing, shared by train and serve (no skew)
- `src/train.py`    logistic-regression baseline vs XGBoost, both logged to MLflow; best by ROC-AUC saved
- `src/serve.py`    `/predict`, `/model`, `/health` with validated inputs

## Run
```bash
pip install -r requirements.txt
python -m src.train        # logs runs to ./mlflow.db, writes models/
mlflow ui                  # compare runs
uvicorn src.serve:app --reload
curl -X POST localhost:8000/predict -H 'content-type: application/json' -d \
 '{"tenure_months":3,"monthly_charges":95,"support_calls":4,"num_services":1,"late_payments":2,
   "contract":"month-to-month","internet_service":"fiber","payment_method":"cheque"}'
pytest -q
docker build -t churn . && docker run -p 8000:8000 churn
```
Note: metrics on synthetic data only show the pipeline works; they say nothing about real-world performance.
