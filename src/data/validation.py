from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple
import pandas as pd

@dataclass(frozen=True)
class ValidationIssue:
    kind: str
    message: str

def validate_schema(df: pd.DataFrame, schema: Dict[str, Any]) -> List[ValidationIssue]:
    issues: List[ValidationIssue] = []

    required = schema.get("required_columns", [])
    missing = [c for c in required if c not in df.columns]
    if missing:
        issues.append(ValidationIssue("missing_columns", f"Missing columns: {missing}"))

    ranges: Dict[str, Tuple[float, float]] = schema.get("numerical_ranges", {})
    for col, (lo, hi) in ranges.items():
        if col in df.columns:
            if df[col].isna().any():
                issues.append(ValidationIssue("nulls", f"Nulls present in {col}"))
            bad = df[(df[col] < lo) | (df[col] > hi)]
            if len(bad) > 0:
                issues.append(ValidationIssue("range", f"{col} out of range [{lo},{hi}] rows={len(bad)}"))

    allowed = schema.get("categorical_allowed", {})
    for col, vals in allowed.items():
        if col in df.columns:
            bad = df[~df[col].isin(vals)]
            if len(bad) > 0:
                issues.append(ValidationIssue("category", f"{col} has unexpected values rows={len(bad)}"))

    return issues
