from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)
VALID = {
    "age": 45, "sex": 1, "bmi": 28.4, "systolic_bp": 130, "diastolic_bp": 85,
    "fasting_glucose": 140, "hba1c": 6.9, "fasting_insulin": 18.5,
    "total_cholesterol": 190, "hdl": 45, "ldl": 110, "triglycerides": 170,
    "smoker": 0, "physically_active": 1, "family_history_diabetes": 1,
}

def test_root():
    assert client.get("/").status_code == 200

def test_health():
    body = client.get("/health").json()
    assert body["status"] == "healthy"

def test_model():
    body = client.get("/model").json()
    assert body["model_name"] == "Random Forest"

def test_predict_valid():
    response = client.post("/predict", json=VALID)
    assert response.status_code == 200
    assert response.json()["model_name"] == "Random Forest"
    assert response.json()["predicted_class"] in [0, 1]

def test_predict_invalid_value():
    bad = dict(VALID, age=500)
    assert client.post("/predict", json=bad).status_code == 422

def test_predict_missing_field():
    bad = dict(VALID); del bad["bmi"]
    assert client.post("/predict", json=bad).status_code == 422
