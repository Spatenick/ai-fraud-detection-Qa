from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd


def derive_hour(transaction_dt: pd.Series) -> pd.Series:
    """
    IEEE-CIS: TransactionDT is seconds from a reference time (not a real timestamp).
    We can still derive a stable 'hour of day' proxy by modulo 24h.
    """
    return ((transaction_dt // 3600) % 24).astype("int16")


def derive_tx_count_24h(df: pd.DataFrame, user_col: str = "card1") -> pd.Series:
    """
    Approximate number of transactions per user per (pseudo) day.
    - Create day bucket from TransactionDT // 86400
    - Count transactions per (user, day)
    """
    day_bucket = (df["TransactionDT"] // 86400).astype("int32")
    return df.groupby([user_col, day_bucket])["TransactionDT"].transform("count").astype("int16")


def derive_account_age_days(df: pd.DataFrame) -> pd.Series:
    """
    Use D1 as a rough proxy for account age days if present.
    Fall back to a constant if missing.
    """
    if "D1" in df.columns:
        age = df["D1"].copy()
        age = age.fillna(age.median())
        age = age.clip(lower=0, upper=3650)
        return age.round().astype("int32")
    return pd.Series([180] * len(df), index=df.index, dtype="int32")


def derive_device(identity: pd.DataFrame | None, index: pd.Index) -> pd.Series:
    """
    Map identity DeviceType into our allowed values.
    If missing, default to 'web'.
    """
    if identity is None or "DeviceType" not in identity.columns:
        return pd.Series(["web"] * len(index), index=index, dtype="string")

    dev = identity["DeviceType"].reindex(index)
    dev = dev.fillna("web").astype("string").str.lower()

    mapped = dev.where(~dev.str.contains("mobile|tablet"), dev)
    mapped = mapped.where(~mapped.str.contains("mobile"), "mobile")
    mapped = mapped.where(~mapped.str.contains("tablet"), "tablet")
    mapped = mapped.where(mapped.isin(["mobile", "tablet"]), "web")
    return mapped


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tx", required=True, help="Path to train_transaction.csv or test_transaction.csv")
    ap.add_argument("--id", default=None, help="Optional path to train_identity.csv or test_identity.csv")
    ap.add_argument("--out", required=True, help="Output CSV path in project schema")
    ap.add_argument("--country", default="US", help="Country code to set. Default US.")
    ap.add_argument("--limit", type=int, default=None, help="Optional row limit for quick experiments")
    args = ap.parse_args()

    tx_path = Path(args.tx)
    id_path = Path(args.id) if args.id else None
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    usecols = ["TransactionID", "TransactionDT", "TransactionAmt", "card1"]
    tx_header = pd.read_csv(tx_path, nrows=0).columns.tolist()
    if "D1" in tx_header:
        usecols.append("D1")
    if "isFraud" in tx_header:
        usecols.append("isFraud")

    df = pd.read_csv(tx_path, usecols=usecols)
    if args.limit:
        df = df.head(args.limit).copy()

    identity = None
    if id_path and id_path.exists():
        id_usecols = ["TransactionID"]
        id_header = pd.read_csv(id_path, nrows=0).columns.tolist()
        if "DeviceType" in id_header:
            id_usecols.append("DeviceType")
        identity = pd.read_csv(id_path, usecols=id_usecols).set_index("TransactionID")

    df = df.set_index("TransactionID", drop=False)

    mapped = pd.DataFrame(index=df.index)
    mapped["amount"] = df["TransactionAmt"].astype("float32")
    mapped["hour"] = derive_hour(df["TransactionDT"])
    mapped["account_age_days"] = derive_account_age_days(df)
    mapped["tx_count_24h"] = derive_tx_count_24h(df, user_col="card1")
    mapped["device"] = derive_device(identity, mapped.index)
    mapped["country"] = args.country

    if "isFraud" in df.columns:
        mapped["label"] = df["isFraud"].fillna(0).astype("int8")
    else:
        mapped["label"] = 0

    mapped["amount"] = mapped["amount"].clip(lower=0, upper=100000)
    mapped["hour"] = mapped["hour"].clip(lower=0, upper=23)
    mapped["account_age_days"] = mapped["account_age_days"].clip(lower=0, upper=3650)
    mapped["tx_count_24h"] = mapped["tx_count_24h"].clip(lower=0, upper=500)

    mapped.to_csv(out_path, index=False)
    print(f"✅ Wrote mapped dataset: {out_path} (rows={len(mapped)})")


if __name__ == "__main__":
    main()
