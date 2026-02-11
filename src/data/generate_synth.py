from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

COUNTRIES = ["GB", "US", "IN", "DE", "FR", "ES", "NL", "SE", "NO", "IE"]
DEVICES = ["mobile", "web", "tablet"]

def generate(rows: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    amount = np.clip(rng.gamma(shape=2.0, scale=800.0, size=rows), 1, 100000)
    hour = rng.integers(0, 24, size=rows)
    account_age_days = np.clip(rng.normal(loc=365, scale=500, size=rows), 0, 3650).astype(int)
    tx_count_24h = np.clip(rng.poisson(lam=4, size=rows), 0, 500)

    device = rng.choice(DEVICES, size=rows, p=[0.55, 0.4, 0.05])
    country = rng.choice(COUNTRIES, size=rows)

    fraud_score = (
        (amount > 5000).astype(int) * 1.2
        + ((hour <= 5) | (hour >= 23)).astype(int) * 0.8
        + (account_age_days < 30).astype(int) * 1.1
        + (tx_count_24h > 12).astype(int) * 1.0
        + (device == "mobile").astype(int) * 0.3
    )
    prob = 1 / (1 + np.exp(-(-2.3 + fraud_score)))
    label = (rng.random(rows) < prob).astype(int)

    return pd.DataFrame(
        {
            "amount": amount,
            "hour": hour,
            "account_age_days": account_age_days,
            "tx_count_24h": tx_count_24h,
            "device": device,
            "country": country,
            "label": label,
        }
    )

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = generate(args.rows, args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Wrote {len(df)} rows -> {out}")

if __name__ == "__main__":
    main()
