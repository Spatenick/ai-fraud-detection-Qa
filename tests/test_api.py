import pytest
from fastapi.testclient import TestClient
from src.api.main import app

@pytest.fixture()
def client():
    return TestClient(app)

def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert "status" in r.json()

def test_predict_requires_model(client):
    r = client.post("/predict", json={
        "amount": 100,
        "hour": 12,
        "account_age_days": 100,
        "tx_count_24h": 1,
        "device": "web",
        "country": "GB"
    })
    assert r.status_code in (503, 200)
