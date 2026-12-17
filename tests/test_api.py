from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)


def test_predict():
    r = client.post("/predict", json=client.get("/example").json())
    assert r.status_code == 200 and 0 <= r.json()["risk_score"] <= 1


def test_missing_fields():
    assert client.post("/predict", json={"Age": 30}).status_code == 422
