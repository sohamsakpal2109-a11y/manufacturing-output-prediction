
from __future__ import annotations

from .model_pipeline import (
    load_artifact,
    predict_output,
    classify_underperformance,
    recommendations_for_input,
)

_ARTIFACT = None


def _get_artifact():
    global _ARTIFACT
    if _ARTIFACT is None:
        _ARTIFACT = load_artifact()
    return _ARTIFACT


def predict_output_with_details(data: dict):
    artifact = _get_artifact()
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


def predict_output_legacy(data):
    """Backward-compatible helper accepting a list in the original UI order."""
    columns = [
        "Injection_Temperature",
        "Injection_Pressure",
        "Cycle_Time",
        "Cooling_Time",
        "Material_Viscosity",
        "Ambient_Temperature",
        "Machine_Age",
        "Operator_Experience",
        "Maintenance_Hours",
    ]
    payload = dict(zip(columns, data))
    payload.update({
        "Shift": "Day",
        "Machine_Type": "Type_A",
        "Material_Grade": "Standard",
        "Day_of_Week": "Monday",
        "Temperature_Pressure_Ratio": payload["Injection_Temperature"] / max(payload["Injection_Pressure"], 1e-9),
        "Total_Cycle_Time": payload["Cycle_Time"] + payload["Cooling_Time"],
        "Efficiency_Score": 0.20,
        "Machine_Utilization": 0.35,
        "Hour": 12,
        "Month": 1,
    })
    return predict_output(payload, _get_artifact())
