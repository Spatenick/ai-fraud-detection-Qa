import pandas as pd
from src.utils.io import read_yaml
from src.data.validation import validate_schema
from src.settings import settings

def test_schema_validation_passes_minimal():
    schema = read_yaml(settings.schema_path)
    df = pd.DataFrame({
        "amount": [10, 5000],
        "hour": [1, 23],
        "account_age_days": [10, 500],
        "tx_count_24h": [1, 20],
        "device": ["mobile", "web"],
        "country": ["GB", "US"],
        "label": [0, 1],
    })
    issues = validate_schema(df, schema)
    assert issues == []
