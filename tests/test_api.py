import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from fastapi.testclient import TestClient
from main import app

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "underwrite backend is running"


def test_predict_low_risk_applicant():
    payload = {
        "revolving_utilization": 0.1,
        "age": 50,
        "late_30_59_days_count": 0,
        "debt_ratio": 0.2,
        "monthly_income": 6000,
        "open_credit_lines": 10,
        "late_90_days_count": 0,
        "real_estate_loans": 2,
        "late_60_89_days_count": 0,
        "dependents": 1,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert 0 <= data["probability_of_default"] <= 1
    assert data["decision"] in ("approve", "review")
    assert data["probability_of_default"] < 0.5


def test_predict_high_risk_applicant():
    payload = {
        "revolving_utilization": 1.5,
        "age": 30,
        "late_30_59_days_count": 5,
        "debt_ratio": 3.0,
        "monthly_income": None,
        "open_credit_lines": 2,
        "late_90_days_count": 4,
        "real_estate_loans": 0,
        "late_60_89_days_count": 3,
        "dependents": None,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["probability_of_default"] > 0.5


def test_missing_required_field_returns_422():
    response = client.post("/predict", json={"age": 40})
    assert response.status_code == 422