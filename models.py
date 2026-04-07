# models.py
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
from enum import Enum

class Urgency(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

class Patient(BaseModel):
    patient_id: str
    name: str
    urgency: Urgency
    arrival_time: float        # minutes since start of OPD
    estimated_consult_time: float  # minutes needed
    assigned_doctor: Optional[str] = None
    wait_time: float = 0.0
    served: bool = False

class Doctor(BaseModel):
    doctor_id: str
    name: str
    specialty: str
    available_at: float = 0.0  # minute when doctor becomes free
    patients_seen: int = 0

class ScheduleAction(BaseModel):
    patient_id: str
    doctor_id: str

class OPDObservation(BaseModel):
    current_time: float
    waiting_patients: List[Dict[str, Any]]
    doctors: List[Dict[str, Any]]
    queue_length: int
    avg_wait_time: float
    critical_patients_waiting: int

class StepResult(BaseModel):
    observation: OPDObservation
    reward: float
    done: bool
    info: Dict[str, Any]

class ResetResult(BaseModel):
    observation: OPDObservation
    info: Dict[str, Any]

class StateResult(BaseModel):
    state: Dict[str, Any]
    current_time: float
    total_patients: int
    served_patients: int
    waiting_patients: int