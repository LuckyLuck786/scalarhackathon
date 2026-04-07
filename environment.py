# environment.py
import random
import numpy as np
from typing import Dict, Any, List, Optional, Tuple
from models import Patient, Doctor, ScheduleAction, OPDObservation, Urgency

URGENCY_PRIORITY = {
    Urgency.CRITICAL: 4,
    Urgency.HIGH: 3,
    Urgency.MEDIUM: 2,
    Urgency.LOW: 1
}

URGENCY_MAX_WAIT = {
    Urgency.CRITICAL: 5,    # max 5 minutes acceptable
    Urgency.HIGH: 15,
    Urgency.MEDIUM: 30,
    Urgency.LOW: 60
}

class HospitalOPDEnvironment:
    """
    OpenEnv-compliant Hospital OPD Scheduling Environment.
    The agent must assign waiting patients to available doctors
    to minimize wait times and prioritize critical cases.
    """

    def __init__(self, task_difficulty: str = "easy", seed: int = 42):
        self.task_difficulty = task_difficulty
        self.seed = seed
        self.rng = random.Random(seed)
        self.np_rng = np.random.RandomState(seed)

        # Config by difficulty
        self.config = {
            "easy":   {"num_doctors": 4, "num_patients": 10, "emergency_prob": 0.05, "time_limit": 120},
            "medium": {"num_doctors": 3, "num_patients": 20, "emergency_prob": 0.15, "time_limit": 180},
            "hard":   {"num_doctors": 2, "num_patients": 30, "emergency_prob": 0.25, "time_limit": 240},
        }[task_difficulty]

        self.current_time: float = 0.0
        self.doctors: List[Doctor] = []
        self.waiting_patients: List[Patient] = []
        self.served_patients: List[Patient] = []
        self.patient_queue: List[Patient] = []  # future arrivals
        self.total_reward: float = 0.0
        self.step_count: int = 0
        self._initialized = False

    def reset(self, seed: Optional[int] = None) -> Tuple[OPDObservation, Dict]:
        if seed is not None:
            self.seed = seed
            self.rng = random.Random(seed)
            self.np_rng = np.random.RandomState(seed)

        self.current_time = 0.0
        self.step_count = 0
        self.total_reward = 0.0
        self.served_patients = []

        # Create doctors
        specialties = ["General", "Cardiology", "Orthopedics", "Pediatrics", "Neurology"]
        self.doctors = [
            Doctor(
                doctor_id=f"D{i+1}",
                name=f"Dr. {['Sharma','Reddy','Patel','Nair','Iyer'][i % 5]}",
                specialty=specialties[i % len(specialties)],
                available_at=0.0
            )
            for i in range(self.config["num_doctors"])
        ]

        # Generate patient arrivals
        self.patient_queue = self._generate_patients()
        self.waiting_patients = []

        # Load initial patients who arrive at time 0
        self._advance_arrivals()
        self._initialized = True

        obs = self._get_observation()
        return obs, {"task": self.task_difficulty, "config": self.config}

    def step(self, action: ScheduleAction) -> Tuple[OPDObservation, float, bool, Dict]:
        if not self._initialized:
            raise RuntimeError("Call reset() before step()")

        reward = 0.0
        info = {}

        # --- Execute action: assign patient to doctor ---
        patient = self._find_patient(action.patient_id)
        doctor = self._find_doctor(action.doctor_id)

        if patient is None or doctor is None:
            # Invalid action penalty
            reward = -0.1
            info["error"] = f"Invalid patient {action.patient_id} or doctor {action.doctor_id}"
        elif doctor.available_at > self.current_time + 0.01:
            # Doctor not available yet
            reward = -0.05
            info["warning"] = f"Doctor {action.doctor_id} not yet available"
        else:
            # Valid assignment
            wait = self.current_time - patient.arrival_time
            patient.wait_time = wait
            patient.assigned_doctor = action.doctor_id
            patient.served = True

            # Doctor becomes free after consultation
            doctor.available_at = max(doctor.available_at, self.current_time) + patient.estimated_consult_time
            doctor.patients_seen += 1

            # Remove from waiting
            self.waiting_patients = [p for p in self.waiting_patients if p.patient_id != action.patient_id]
            self.served_patients.append(patient)

            # Compute reward
            reward = self._compute_reward(patient, wait)
            self.total_reward += reward
            info["assigned"] = f"{action.patient_id} → {action.doctor_id}, wait={wait:.1f}min"

        # --- Advance time ---
        self.current_time += 5.0  # 5-minute timesteps
        self.step_count += 1

        # Bring in new arrivals
        self._advance_arrivals()

        # Add random walk-in emergency
        if self.rng.random() < self.config["emergency_prob"]:
            self._add_emergency()

        obs = self._get_observation()
        done = self._is_done()

        info.update({
            "total_reward": self.total_reward,
            "step": self.step_count,
            "served": len(self.served_patients),
            "waiting": len(self.waiting_patients)
        })

        return obs, reward, done, info

    def state(self) -> Dict[str, Any]:
        return {
            "current_time": self.current_time,
            "step_count": self.step_count,
            "total_reward": self.total_reward,
            "task_difficulty": self.task_difficulty,
            "doctors": [d.dict() for d in self.doctors],
            "waiting_patients": [p.dict() for p in self.waiting_patients],
            "served_patients_count": len(self.served_patients),
            "queue_remaining": len(self.patient_queue),
            "avg_wait_time": self._avg_wait_time(),
            "critical_waiting": sum(1 for p in self.waiting_patients if p.urgency == Urgency.CRITICAL)
        }

    # ────────────────────────────────────────────
    # Private helpers
    # ────────────────────────────────────────────

    def _generate_patients(self) -> List[Patient]:
        patients = []
        urgency_weights = [0.5, 0.3, 0.15, 0.05]  # low, medium, high, critical
        urgencies = [Urgency.LOW, Urgency.MEDIUM, Urgency.HIGH, Urgency.CRITICAL]

        for i in range(self.config["num_patients"]):
            arrival = self.rng.uniform(0, self.config["time_limit"] * 0.8)
            urgency = self.rng.choices(urgencies, weights=urgency_weights)[0]
            consult_time = {
                Urgency.LOW: self.rng.uniform(5, 15),
                Urgency.MEDIUM: self.rng.uniform(10, 20),
                Urgency.HIGH: self.rng.uniform(15, 30),
                Urgency.CRITICAL: self.rng.uniform(20, 40),
            }[urgency]

            patients.append(Patient(
                patient_id=f"P{i+1:03d}",
                name=f"Patient_{i+1}",
                urgency=urgency,
                arrival_time=round(arrival, 1),
                estimated_consult_time=round(consult_time, 1)
            ))

        return sorted(patients, key=lambda p: p.arrival_time)

    def _advance_arrivals(self):
        arrived = [p for p in self.patient_queue if p.arrival_time <= self.current_time]
        self.patient_queue = [p for p in self.patient_queue if p.arrival_time > self.current_time]
        self.waiting_patients.extend(arrived)
        # Sort by urgency priority, then arrival time
        self.waiting_patients.sort(
            key=lambda p: (-URGENCY_PRIORITY[p.urgency], p.arrival_time)
        )

    def _add_emergency(self):
        emergency = Patient(
            patient_id=f"E{self.step_count:03d}",
            name=f"Emergency_{self.step_count}",
            urgency=Urgency.CRITICAL,
            arrival_time=self.current_time,
            estimated_consult_time=self.rng.uniform(20, 40)
        )
        self.waiting_patients.insert(0, emergency)

    def _compute_reward(self, patient: Patient, wait_time: float) -> float:
        max_acceptable = URGENCY_MAX_WAIT[patient.urgency]
        priority = URGENCY_PRIORITY[patient.urgency]

        # Base reward: higher for urgent patients seen quickly
        if wait_time <= max_acceptable:
            base = 0.5 + 0.5 * (1 - wait_time / max_acceptable)
        else:
            # Penalty proportional to how much over limit
            overage = (wait_time - max_acceptable) / max_acceptable
            base = max(-1.0, -0.5 * overage)

        # Urgency multiplier
        urgency_bonus = (priority - 1) * 0.1

        reward = min(1.0, base + urgency_bonus)
        return round(reward, 4)

    def _get_observation(self) -> OPDObservation:
        return OPDObservation(
            current_time=self.current_time,
            waiting_patients=[
                {
                    "patient_id": p.patient_id,
                    "urgency": p.urgency.value,
                    "arrival_time": p.arrival_time,
                    "wait_so_far": round(self.current_time - p.arrival_time, 1),
                    "estimated_consult_time": p.estimated_consult_time
                }
                for p in self.waiting_patients
            ],
            doctors=[
                {
                    "doctor_id": d.doctor_id,
                    "specialty": d.specialty,
                    "available_at": d.available_at,
                    "is_free": d.available_at <= self.current_time,
                    "patients_seen": d.patients_seen
                }
                for d in self.doctors
            ],
            queue_length=len(self.waiting_patients),
            avg_wait_time=self._avg_wait_time(),
            critical_patients_waiting=sum(
                1 for p in self.waiting_patients if p.urgency == Urgency.CRITICAL
            )
        )

    def _find_patient(self, patient_id: str) -> Optional[Patient]:
        for p in self.waiting_patients:
            if p.patient_id == patient_id:
                return p
        return None

    def _find_doctor(self, doctor_id: str) -> Optional[Doctor]:
        for d in self.doctors:
            if d.doctor_id == doctor_id:
                return d
        return None

    def _avg_wait_time(self) -> float:
        if not self.served_patients:
            return 0.0
        return round(sum(p.wait_time for p in self.served_patients) / len(self.served_patients), 2)

    def _is_done(self) -> bool:
        no_more_patients = len(self.patient_queue) == 0 and len(self.waiting_patients) == 0
        time_exceeded = self.current_time >= self.config["time_limit"]
        return no_more_patients or time_exceeded