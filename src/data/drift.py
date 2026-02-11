from __future__ import annotations
from dataclasses import dataclass
from typing import List
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

@dataclass(frozen=True)
class DriftResult:
    feature: str
    psi: float | None
    ks_pvalue: float | None

def _psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    q = np.linspace(0, 1, bins + 1)
    edges = np.quantile(expected, q)
    edges[0] = -np.inf
    edges[-1] = np.inf

    e_counts, _ = np.histogram(expected, bins=edges)
    a_counts, _ = np.histogram(actual, bins=edges)

    e_perc = e_counts / max(e_counts.sum(), 1)
    a_perc = a_counts / max(a_counts.sum(), 1)

    e_perc = np.clip(e_perc, 1e-6, 1)
    a_perc = np.clip(a_perc, 1e-6, 1)

    return float(np.sum((a_perc - e_perc) * np.log(a_perc / e_perc)))

def detect_drift_numeric(reference: pd.DataFrame, current: pd.DataFrame, numeric_features: List[str]) -> List[DriftResult]:
    results: List[DriftResult] = []
    for f in numeric_features:
        if f not in reference.columns or f not in current.columns:
            continue
        ref = reference[f].dropna().to_numpy()
        cur = current[f].dropna().to_numpy()
        if len(ref) < 50 or len(cur) < 50:
            results.append(DriftResult(f, psi=None, ks_pvalue=None))
            continue
        psi = _psi(ref, cur, bins=10)
        ks = ks_2samp(ref, cur)
        results.append(DriftResult(f, psi=psi, ks_pvalue=float(ks.pvalue)))
    return results

def drift_violations(drift_results: List[DriftResult], psi_threshold: float, ks_pvalue_min: float) -> List[str]:
    violations: List[str] = []
    for r in drift_results:
        if r.psi is not None and r.psi > psi_threshold:
            violations.append(f"{r.feature}: PSI {r.psi:.4f} > {psi_threshold}")
        if r.ks_pvalue is not None and r.ks_pvalue < ks_pvalue_min:
            violations.append(f"{r.feature}: KS p-value {r.ks_pvalue:.4g} < {ks_pvalue_min}")
    return violations
