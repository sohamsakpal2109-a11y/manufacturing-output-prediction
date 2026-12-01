
from __future__ import annotations

from typing import Literal
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from backend.model_pipeline import (
    load_artifact,
    dataset_summary,
    prepare_prediction_input,
    predict_output,
    classify_underperformance,
    recommendations_for_input,
)

app = FastAPI(
    title="Manufacturing Equipment Output Prediction API",
    description="TNS India Foundation AI/ML capstone API using Linear Regression.",
    version="2.0.0",
)

artifact = load_artifact()


class PredictionInput(BaseModel):
    Injection_Temperature: float
    Injection_Pressure: float
    Cycle_Time: float
    Cooling_Time: float
    Material_Viscosity: float | None = None
    Ambient_Temperature: float | None = None
    Machine_Age: float
    Operator_Experience: float | None = None
    Maintenance_Hours: float
    Shift: Literal["Day", "Evening", "Night"]
    Machine_Type: Literal["Type_A", "Type_B", "Type_C"]
    Material_Grade: Literal["Economy", "Standard", "Premium"]
    Day_of_Week: Literal[
        "Monday", "Tuesday", "Wednesday", "Thursday",
        "Friday", "Saturday", "Sunday"
    ]
    Temperature_Pressure_Ratio: float
    Total_Cycle_Time: float
    Efficiency_Score: float
    Machine_Utilization: float
    Hour: int = Field(default=12, ge=0, le=23)
    Month: int = Field(default=1, ge=1, le=12)


@app.get("/")
def root():
    return {
        "application": "Manufacturing Equipment Output Prediction",
        "model": "Linear Regression",
        "status": "running",
    }


@app.get("/health")
def health():
    return {"status": "healthy", "model_loaded": artifact is not None}


@app.get("/metrics")
def metrics():
    return artifact["metrics"]


@app.get("/dataset-summary")
def dataset():
    return dataset_summary()


@app.get("/feature-importance")
def feature_importance():
    return artifact["feature_importance"]


@app.get("/operating-ranges")
def operating_ranges():
    return artifact["operating_ranges"]


@app.post("/predict")
def predict(payload: PredictionInput):
    try:
        data = payload.model_dump()
        prediction = predict_output(data, artifact)
        threshold = float(artifact["threshold"])
        status = classify_underperformance(prediction, threshold)
        recommendations = recommendations_for_input(data, prediction, artifact)

        return {
            "predicted_parts_per_hour": round(prediction, 2),
            "status": status,
            "underperformance_threshold": round(threshold, 2),
            "recommendations": recommendations,
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
