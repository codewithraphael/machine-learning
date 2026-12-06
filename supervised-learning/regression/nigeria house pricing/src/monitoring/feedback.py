"""Placeholder interface for collecting delayed actual-rent labels.

Do not treat model predictions as ground truth. Join predictions to verified outcomes
using a privacy-reviewed identifier and evaluate only after the outcome is observed.
"""
def record_actual_outcome(prediction_id: int, actual_rent_ngn: float) -> dict:
    if actual_rent_ngn <= 0:
        raise ValueError("Actual rent must be positive")
    return {"prediction_id": prediction_id, "actual_rent_ngn": actual_rent_ngn, "status": "accepted"}
