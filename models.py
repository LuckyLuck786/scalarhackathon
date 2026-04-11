# models.py
from __future__ import annotations
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from enum import Enum


class Urgency(str, Enum):
    LOW      = "low"
    MEDIUM   = "medium"
    HIGH     = "high"
    CRITICAL = "critical"


class Patient(BaseModel):
    patient_id:             str
    name:                   str
    urgency:                Urgency
    arrival_time:           float
    estimated_consult_time: float
    assigned_doctor:        Optional[str] = None
    wait_time:              float         = 0.0
    served:                 bool          = False

    model_config = {"use_enum_values": True}

    def safe_dict(self) -> Dict[str, Any]:
        """Works on both Pydantic v1 and v2."""
        try:
            return self.model_dump()
        except AttributeError:
            return self.dict()


class Doctor(BaseModel):
    doctor_id:     str
    name:          str
    specialty:     str
    available_at:  float = 0.0
    patients_seen: int   = 0

    def safe_dict(self) -> Dict[str, Any]:
        try:
            return self.model_dump()
        except AttributeError:
            return self.dict()


class ScheduleAction(BaseModel):
    patient_id: str = Field(
        default="NOOP",
        description="Patient ID (e.g. P001, E003) or NOOP to skip",
    )
    doctor_id: str = Field(
        default="NOOP",
        description="Doctor ID (e.g. D1, D2) or NOOP to skip",
    )

    model_config = {
        "json_schema_extra": {
            "example": {"patient_id": "P001", "doctor_id": "D1"}
        }
    }


class OPDObservation(BaseModel):
    current_time:              float
    waiting_patients:          List[Dict[str, Any]]
    doctors:                   List[Dict[str, Any]]
    queue_length:              int
    avg_wait_time:             float
    critical_patients_waiting: int

    def safe_dict(self) -> Dict[str, Any]:
        try:
            return self.model_dump()
        except AttributeError:
            return self.dict()