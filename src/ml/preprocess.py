from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

NUMERIC = ["amount", "hour", "account_age_days", "tx_count_24h"]
CATEGORICAL = ["device", "country"]

@dataclass
class PreprocessArtifacts:
    onehot_columns: List[str]
    num_means: Dict[str, float]
    num_stds: Dict[str, float]

def _onehot(df: pd.DataFrame) -> pd.DataFrame:
    cat = pd.get_dummies(df[CATEGORICAL], prefix=CATEGORICAL, dummy_na=False)
    num = df[NUMERIC].astype(float)
    return pd.concat([num, cat], axis=1)

def fit_preprocess(df: pd.DataFrame) -> Tuple[pd.DataFrame, PreprocessArtifacts]:
    feats = _onehot(df)

    num_means = {c: float(feats[c].mean()) for c in NUMERIC}
    num_stds = {c: float(feats[c].std(ddof=0) if feats[c].std(ddof=0) > 0 else 1.0) for c in NUMERIC}

    feats_scaled = feats.copy()
    for c in NUMERIC:
        feats_scaled[c] = (feats_scaled[c] - num_means[c]) / num_stds[c]

    artifacts = PreprocessArtifacts(
        onehot_columns=list(feats_scaled.columns),
        num_means=num_means,
        num_stds=num_stds,
    )
    return feats_scaled, artifacts

def transform(df: pd.DataFrame, artifacts: PreprocessArtifacts) -> pd.DataFrame:
    feats = _onehot(df)

    for col in artifacts.onehot_columns:
        if col not in feats.columns:
            feats[col] = 0.0

    feats = feats[artifacts.onehot_columns].copy()

    for c in NUMERIC:
        feats[c] = (feats[c] - artifacts.num_means[c]) / artifacts.num_stds[c]

    return feats.astype(float)

def to_numpy(feats: pd.DataFrame) -> np.ndarray:
    return feats.to_numpy(dtype=np.float32, copy=True)
