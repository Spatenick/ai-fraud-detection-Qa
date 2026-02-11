# AI Fraud QA (PyTorch) – Model Validation + Drift + API Regression

This project demonstrates **production-style testing for ML systems**:
- Data quality validation (schema, ranges, allowed categories)
- PyTorch model training with **quality gates** (ROC-AUC / precision / recall thresholds)
- Drift detection (PSI + KS test) vs a reference snapshot
- Serving predictions via FastAPI
- Automated tests with pytest
- CI pipeline in GitHub Actions that blocks regressions

## Quickstart
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.data.generate_synth --out data/sample/transactions.csv --rows 5000
python -m src.data.generate_synth --out data/reference/reference.csv --rows 5000 --seed 123

python -m src.ml.train_torch --data data/sample/transactions.csv
pytest -q

uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

## API
- GET `/health`
- POST `/predict`

Example:
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"amount":2500,"hour":2,"account_age_days":15,"tx_count_24h":12,"device":"mobile","country":"GB"}'
```

## Using IEEE-CIS Fraud Detection (Kaggle) (Optional)

1) Download the dataset from Kaggle:
- `train_transaction.csv`
- `train_identity.csv` (optional but recommended)

2) Place them somewhere locally (example):
- `data/raw/train_transaction.csv`
- `data/raw/train_identity.csv`

3) Convert to the project schema:
```bash
python -m src.data.map_ieee_cis \
  --tx data/raw/train_transaction.csv \
  --id data/raw/train_identity.csv \
  --out data/sample/ieee_cis_mapped.csv
```

4) (Optional) Create a reference snapshot for drift checks:
```bash
python -m src.data.map_ieee_cis \
  --tx data/raw/train_transaction.csv \
  --id data/raw/train_identity.csv \
  --out data/reference/reference.csv \
  --limit 50000
```

5) Train with quality gates:
```bash
python -m src.ml.train_torch --data data/sample/ieee_cis_mapped.csv
```

Notes:
- IEEE-CIS is US-centric; this mapper sets `country="US"` by default.
- `hour` is derived from `TransactionDT` (a relative time proxy).
- `tx_count_24h` is approximated as per-card1 transaction count in a 24h bucket.
- If you map `test_transaction.csv` (no labels), the script sets `label=0` by default.
