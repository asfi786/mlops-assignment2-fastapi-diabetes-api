from typing import Literal
from pydantic import BaseModel, Field

class PatientData(BaseModel):
    age: int = Field(..., ge=1, le=120, examples=[45])
    sex: Literal[0, 1] = Field(..., examples=[1])
    bmi: float = Field(..., ge=10, le=70, examples=[28.4])
    systolic_bp: int = Field(..., ge=70, le=250, examples=[130])
    diastolic_bp: int = Field(..., ge=40, le=150, examples=[85])
    fasting_glucose: int = Field(..., ge=50, le=400, examples=[140])
    hba1c: float = Field(..., ge=3, le=15, examples=[6.9])
    fasting_insulin: float = Field(..., ge=0, le=100, examples=[18.5])
    total_cholesterol: int = Field(..., ge=50, le=400, examples=[190])
    hdl: int = Field(..., ge=10, le=120, examples=[45])
    ldl: int = Field(..., ge=10, le=300, examples=[110])
    triglycerides: int = Field(..., ge=30, le=600, examples=[170])
    smoker: Literal[0, 1] = Field(..., examples=[0])
    physically_active: Literal[0, 1] = Field(..., examples=[1])
    family_history_diabetes: Literal[0, 1] = Field(..., examples=[1])

class PredictionResponse(BaseModel):
    model_name: str
    predicted_class: int
    prediction_label: str
    probability_diabetes: float
