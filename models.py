# models.py
from __future__ import annotations
from pydantic import BaseModel, Field
from typing import Any, Dict, List, Optional


class OPDAction(BaseModel):
    """Action: assign a patient to a doctor."""
    patient_id: str = Field(default="NOOP", description="Patient ID (e.g. P001) or NOOP")
    doctor_id:  str = Field(default="NOOP", description="Doctor ID (e.g. D1) or NOOP")

    model_config = {
        "json_schema_extra": {
            "example": {"patient_id": "P001", "doctor_id": "D1"}
        }
    }


class OPDObservation(BaseModel):
    """Observation returned after reset() and step()."""
    current_time:              float
    waiting_patients:          List[Dict[str, Any]]
    doctors:                   List[Dict[str, Any]]
    queue_length:              int
    avg_wait_time:             float
    critical_patients_waiting: int
    episode_id:                str = ""


class OPDState(BaseModel):
    """Full internal state, returned by state()."""
    episode_id:              str
    current_time:            float
    step_count:              int
    total_reward:            float
    task_difficulty:         str
    seed:                    int
    served_patients_count:   int
    queue_remaining:         int
    avg_wait_time:           float
    critical_waiting:        int
    doctors:                 List[Dict[str, Any]]
    waiting_patients:        List[Dict[str, Any]]
    config:                  Dict[str, Any]