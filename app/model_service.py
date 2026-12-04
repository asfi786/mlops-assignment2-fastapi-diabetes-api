from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "artifacts" / "random_forest.joblib"
SCALER_PATH = ROOT / "artifacts" / "minmax_scaler.joblib"
FEATURES = [
    "age", "sex", "bmi", "systolic_bp", "diastolic_bp", "fasting_glucose",
    "hba1c", "fasting_insulin", "total_cholesterol", "hdl", "ldl",
    "triglycerides", "smoker", "physically_active", "family_history_diabetes",
]
MODEL_NAME = "Random Forest"
MODEL_METRICS = {"accuracy": 1.000, "precision": 1.000, "recall": 1.000}

class DiabetesModelService:
    def __init__(self) -> None:
        self.model = joblib.load(MODEL_PATH)
        self.scaler = joblib.load(SCALER_PATH)

    def predict(self, patient: dict) -> dict:
        frame = pd.DataFrame([[patient[name] for name in FEATURES]], columns=FEATURES)
        scaled = self.scaler.transform(frame)
        predicted = int(self.model.predict(scaled)[0])
        probability = float(self.model.predict_proba(scaled)[0][1])
        return {
            "model_name": MODEL_NAME,
            "predicted_class": predicted,
            "prediction_label": "Diabetes" if predicted == 1 else "No Diabetes",
            "probability_diabetes": round(probability, 4),
        }
