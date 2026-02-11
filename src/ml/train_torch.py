from __future__ import annotations
import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from src.logging_config import setup_logging
from src.settings import settings
from src.utils.io import read_yaml, write_json
from src.data.validation import validate_schema
from src.data.drift import detect_drift_numeric, drift_violations
from src.ml.preprocess import fit_preprocess, transform, to_numpy, NUMERIC
from src.ml.torch_model import FraudMLP

logger = logging.getLogger("train_torch")

def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def batch_iter(X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool = True):
    idx = np.arange(len(X))
    if shuffle:
        np.random.shuffle(idx)
    for i in range(0, len(X), batch_size):
        j = idx[i:i+batch_size]
        yield X[j], y[j]

def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)

    schema = read_yaml(settings.schema_path)
    thresholds = read_yaml(settings.thresholds_path)

    df = pd.read_csv(args.data)

    issues = validate_schema(df, schema)
    if issues:
        for i in issues:
            logger.error("%s: %s", i.kind, i.message)
        raise SystemExit("Data validation failed.")

    # Drift check vs reference snapshot (warn; can be made fatal for deployment pipelines)
    ref_path = Path(settings.reference_data_path)
    if ref_path.exists():
        ref = pd.read_csv(ref_path)
        drift_res = detect_drift_numeric(ref, df, numeric_features=NUMERIC)
        dconf = thresholds["drift"]
        violations = drift_violations(drift_res, dconf["psi_threshold"], dconf["ks_pvalue_min"])
        for v in violations:
            logger.warning("DRIFT: %s", v)

    X_df = df.drop(columns=["label"])
    y = df["label"].astype(int).to_numpy()

    X_train_df, X_test_df, y_train, y_test = train_test_split(
        X_df, y, test_size=0.2, random_state=args.seed, stratify=y
    )

    X_train_feats, prep = fit_preprocess(X_train_df)
    X_test_feats = transform(X_test_df, prep)

    X_train = to_numpy(X_train_feats)
    X_test = to_numpy(X_test_feats)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FraudMLP(input_dim=X_train.shape[1]).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.BCEWithLogitsLoss()

    model.train()
    for epoch in range(1, args.epochs + 1):
        losses = []
        for xb, yb in batch_iter(X_train, y_train, batch_size=args.batch, shuffle=True):
            xb_t = torch.from_numpy(xb).to(device)
            yb_t = torch.from_numpy(yb.astype(np.float32)).to(device)

            opt.zero_grad(set_to_none=True)
            logits = model(xb_t)
            loss = loss_fn(logits, yb_t)
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        logger.info("epoch=%d loss=%.4f", epoch, float(np.mean(losses)))

    model.eval()
    with torch.no_grad():
        xt = torch.from_numpy(X_test).to(device)
        logits = model(xt).cpu().numpy()
        proba = 1 / (1 + np.exp(-logits))

    pred = (proba >= 0.5).astype(int)
    roc = roc_auc_score(y_test, proba)
    prec = precision_score(y_test, pred, zero_division=0)
    rec = recall_score(y_test, pred, zero_division=0)

    logger.info("metrics roc_auc=%.3f precision=%.3f recall=%.3f", roc, prec, rec)

    q = thresholds["model_quality"]
    if roc < q["min_roc_auc"] or prec < q["min_precision"] or rec < q["min_recall"]:
        raise SystemExit(
            f"Model quality gate failed: roc_auc={roc:.3f}, precision={prec:.3f}, recall={rec:.3f} mins={q}"
        )

    art = Path(settings.artifacts_dir)
    art.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), art / "model.pt")

    prep_json = {"onehot_columns": prep.onehot_columns, "num_means": prep.num_means, "num_stds": prep.num_stds}
    write_json(str(art / "preprocess.json"), prep_json)

    metadata = {
        "model_type": "PyTorch FraudMLP",
        "threshold": 0.5,
        "metrics": {"roc_auc": float(roc), "precision": float(prec), "recall": float(rec)},
        "input_dim": int(X_train.shape[1]),
    }
    write_json(str(art / "metadata.json"), metadata)

    logger.info("Saved model to %s", str(art / "model.pt"))
    logger.info("Saved preprocess to %s", str(art / "preprocess.json"))

if __name__ == "__main__":
    main()
