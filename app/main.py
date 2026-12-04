from fastapi import FastAPI, HTTPException
from app.model_service import DiabetesModelService, FEATURES, MODEL_METRICS, MODEL_NAME
from app.schemas import PatientData, PredictionResponse

app = FastAPI(title="Diabetes Prediction API", version="1.0.0")
service = DiabetesModelService()

@app.get("/")
def root() -> dict:
    return {"message": "Welcome to the Diabetes Prediction API"}

@app.get("/health")
def health() -> dict:
    return {"status": "healthy", "model_loaded": True}

@app.get("/model")
def model_info() -> dict:
    return {
        "model_name": MODEL_NAME,
        "task": "Diabetes classification",
        "features": FEATURES,
        "metrics": MODEL_METRICS,
        "preprocessing": "Min-Max scaling fitted on Assignment 1 training data",
    }

@app.post("/predict", response_model=PredictionResponse)
def predict(patient: PatientData) -> dict:
    try:
        return service.predict(patient.model_dump())
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Prediction failed") from exc
