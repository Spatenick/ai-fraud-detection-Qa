from __future__ import annotations
from pathlib import Path
from typing import Any, Dict
import numpy as np
import pandas as pd
import torch

from src.ml.torch_model import FraudMLP
from src.ml.preprocess import PreprocessArtifacts, transform, to_numpy
from src.utils.io import read_json

def load_bundle(artifacts_dir: str):
    art = Path(artifacts_dir)

    prep_raw = read_json(str(art / "preprocess.json"))
    prep = PreprocessArtifacts(
        onehot_columns=list(prep_raw["onehot_columns"]),
        num_means={k: float(v) for k, v in prep_raw["num_means"].items()},
        num_stds={k: float(v) for k, v in prep_raw["num_stds"].items()},
    )

    input_dim = len(prep.onehot_columns)
    model = FraudMLP(input_dim=input_dim)
    state = torch.load(str(art / "model.pt"), map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    return model, prep

def predict_proba(model: torch.nn.Module, prep: PreprocessArtifacts, payload: Dict[str, Any]) -> float:
    df = pd.DataFrame([payload])
    feats = transform(df, prep)
    x = to_numpy(feats)
    with torch.no_grad():
        logits = model(torch.from_numpy(x)).numpy()[0]
        p = float(1 / (1 + np.exp(-logits)))
    return p
