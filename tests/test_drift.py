import pandas as pd
from src.data.drift import detect_drift_numeric, drift_violations

def test_drift_flags_shift():
    ref = pd.DataFrame({
        "amount":[10]*500,
        "hour":[12]*500,
        "account_age_days":[300]*500,
        "tx_count_24h":[2]*500
    })
    cur = pd.DataFrame({
        "amount":[9000]*500,
        "hour":[12]*500,
        "account_age_days":[300]*500,
        "tx_count_24h":[2]*500
    })
    res = detect_drift_numeric(ref, cur, numeric_features=["amount","hour","account_age_days","tx_count_24h"])
    violations = drift_violations(res, psi_threshold=0.2, ks_pvalue_min=0.01)
    assert any("amount" in v for v in violations)
