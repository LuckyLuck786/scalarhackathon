# environment.py
from __future__ import annotations
import logging
import random
import time
from typing import Dict, Any, List, Optional, Tuple

from models import Patient, Doctor, ScheduleAction, OPDObservation, Urgency

log = logging.getLogger("hospital-opd.env")

URGENCY_PRIORITY: Dict[Urgency, int] = {
    Urgency.CRITICAL: 4,
    Urgency.HIGH:     3,
    Urgency.MEDIUM:   2,
    Urgency.LOW:      1,
}

URGENCY_MAX_WAIT: Dict[Urgency, float] = {
    Urgency.CRITICAL: 5.0,
    Urgency.HIGH:     15.0,
    Urgency.MEDIUM:   30.0,
    Urgency.LOW:      60.0,
}


class HospitalOPDEnvironment:
    """
    OpenEnv-compliant Hospital OPD Scheduling Environment.
    Uses dynamic seed so every reset produces different patients.
    """

    CONFIGS: Dict[str, Dict[str, Any]] = {
        "easy":   {"num_doctors": 4, "num_patients": 10, "emergency_prob": 0.05, "time_limit": 120},
        "medium": {"num_doctors": 3, "num_patients": 20, "emergency_prob": 0.15, "time_limit": 180},
        "hard":   {"num_doctors": 2, "num_patients": 30, "emergency_prob": 0.25, "time_limit": 240},
    }

    def __init__(self, task_difficulty: str = "easy", seed: Optional[int] = None):
        if task_difficulty not in self.CONFIGS:
            raise ValueError(f"task_difficulty must be one of {list(self.CONFIGS)}, got '{task_difficulty}'")
        self.task_difficulty = task_difficulty
        self.config          = self.CONFIGS[task_difficulty]
        self.seed            = seed if seed is not None else int(time.time() * 1000) % 999983

        self.current_time:    float          = 0.0
        self.step_count:      int            = 0
        self.total_reward:    float          = 0.0
        self.doctors:         List[Doctor]   = []
        self.waiting_patients: List[Patient] = []
        self.served_patients: List[Patient]  = []
        self.patient_queue:   List[Patient]  = []
        self._initialized:    bool           = False
        self.rng = random.Random(self.seed)

    # ── Public OpenEnv API ────────────────────────────────────────────────────

    def reset(self, seed: Optional[int] = None) -> Tuple[OPDObservation, Dict[str, Any]]:
        """Reset environment. Returns (observation, info)."""
        if seed is not None:
            self.seed = seed
        else:
            self.seed = int(time.time() * 1000) % 999983
        self.rng = random.Random(self.seed)

        self.current_time     = 0.0
        self.step_count       = 0
        self.total_reward     = 0.0
        self.served_patients  = []
        self.waiting_patients = []

        self._init_doctors()
        self.patient_queue = self._generate_patients()
        self._advance_arrivals()
        self._initialized = True

        log.debug(f"Reset | difficulty={self.task_difficulty} seed={self.seed} "
                  f"doctors={len(self.doctors)} patients_queued={len(self.patient_queue)}")
        return self._get_observation(), {
            "task":   self.task_difficulty,
            "config": self.config,
            "seed":   self.seed,
        }

    def step(self, action: ScheduleAction) -> Tuple[OPDObservation, float, bool, Dict[str, Any]]:
        """Take one scheduling step. Returns (observation, reward, done, info)."""
        if not self._initialized:
            raise RuntimeError("Call reset() before step()")

        reward: float         = 0.0
        info:   Dict[str, Any] = {}

        pid = action.patient_id
        did = action.doctor_id

        if pid == "NOOP" or did == "NOOP":
            free = [d for d in self.doctors if d.available_at <= self.current_time]
            reward = -0.05 if (self.waiting_patients and free) else 0.0
            info["action"] = "NOOP"
        else:
            patient = self._find_patient(pid)
            doctor  = self._find_doctor(did)

            if patient is None:
                reward = -0.1
                info["error"] = f"Patient '{pid}' not found in waiting list"
            elif doctor is None:
                reward = -0.1
                info["error"] = f"Doctor '{did}' not found"
            elif doctor.available_at > self.current_time + 0.01:
                reward = -0.05
                info["error"] = f"Doctor {did} not yet available (free at {doctor.available_at:.1f}, now {self.current_time:.1f})"
            else:
                wait             = max(0.0, self.current_time - patient.arrival_time)
                patient.wait_time        = wait
                patient.assigned_doctor  = did
                patient.served           = True

                doctor.available_at  = max(doctor.available_at, self.current_time) + patient.estimated_consult_time
                doctor.patients_seen += 1

                self.waiting_patients = [p for p in self.waiting_patients if p.patient_id != pid]
                self.served_patients.append(patient)

                reward = self._compute_reward(patient, wait)
                self.total_reward += reward
                info["assigned"] = f"{pid} → {did} | wait={wait:.1f}min | reward={reward:.3f}"
                log.debug(info["assigned"])

        self.current_time += 5.0
        self.step_count   += 1
        self._advance_arrivals()

        if self.rng.random() < self.config["emergency_prob"]:
            self._add_emergency()

        obs  = self._get_observation()
        done = self._is_done()

        info.update({
            "total_reward": round(self.total_reward, 4),
            "step":         self.step_count,
            "served":       len(self.served_patients),
            "waiting":      len(self.waiting_patients),
            "current_time": self.current_time,
        })
        return obs, round(reward, 4), done, info

    def state(self) -> Dict[str, Any]:
        """Return full environment state."""
        return {
            "current_time":          self.current_time,
            "step_count":            self.step_count,
            "total_reward":          self.total_reward,
            "task_difficulty":       self.task_difficulty,
            "seed":                  self.seed,
            "doctors":               [self._doctor_dict(d) for d in self.doctors],
            "waiting_patients":      [self._patient_dict(p) for p in self.waiting_patients],
            "served_patients_count": len(self.served_patients),
            "queue_remaining":       len(self.patient_queue),
            "avg_wait_time":         self._avg_wait_time(),
            "critical_waiting":      sum(1 for p in self.waiting_patients
                                         if p.urgency == Urgency.CRITICAL),
            "config":                self.config,
        }

    # ── Private helpers ───────────────────────────────────────────────────────

    def _init_doctors(self):
        specialties = ["General", "Cardiology", "Orthopedics", "Pediatrics", "Neurology"]
        names       = ["Sharma", "Reddy", "Patel", "Nair", "Iyer", "Mehta", "Singh", "Kumar"]
        self.doctors = [
            Doctor(
                doctor_id=f"D{i+1}",
                name=f"Dr. {names[i % len(names)]}",
                specialty=specialties[i % len(specialties)],
                available_at=0.0,
            )
            for i in range(self.config["num_doctors"])
        ]

    def _generate_patients(self) -> List[Patient]:
        urgency_weights = [0.50, 0.30, 0.15, 0.05]
        urgencies       = [Urgency.LOW, Urgency.MEDIUM, Urgency.HIGH, Urgency.CRITICAL]
        consult_ranges  = {
            Urgency.LOW:      (5,  15),
            Urgency.MEDIUM:   (10, 20),
            Urgency.HIGH:     (15, 30),
            Urgency.CRITICAL: (20, 40),
        }
        patients = []
        for i in range(self.config["num_patients"]):
            urgency      = self.rng.choices(urgencies, weights=urgency_weights)[0]
            lo, hi       = consult_ranges[urgency]
            arrival      = self.rng.uniform(0, self.config["time_limit"] * 0.8)
            consult_time = self.rng.uniform(lo, hi)
            patients.append(Patient(
                patient_id=f"P{i+1:03d}",
                name=f"Patient_{i+1}",
                urgency=urgency,
                arrival_time=round(arrival, 1),
                estimated_consult_time=round(consult_time, 1),
            ))
        return sorted(patients, key=lambda p: p.arrival_time)

    def _advance_arrivals(self):
        arrived           = [p for p in self.patient_queue if p.arrival_time <= self.current_time]
        self.patient_queue = [p for p in self.patient_queue if p.arrival_time >  self.current_time]
        self.waiting_patients.extend(arrived)
        self.waiting_patients.sort(key=lambda p: (-URGENCY_PRIORITY[p.urgency], p.arrival_time))

    def _add_emergency(self):
        self.waiting_patients.insert(0, Patient(
            patient_id=f"E{self.step_count:03d}",
            name=f"Emergency_{self.step_count}",
            urgency=Urgency.CRITICAL,
            arrival_time=self.current_time,
            estimated_consult_time=round(self.rng.uniform(20, 40), 1),
        ))

    def _compute_reward(self, patient: Patient, wait_time: float) -> float:
        urgency_val  = patient.urgency if isinstance(patient.urgency, Urgency) else Urgency(patient.urgency)
        max_wait     = URGENCY_MAX_WAIT[urgency_val]
        priority     = URGENCY_PRIORITY[urgency_val]
        if wait_time <= max_wait:
            base = 0.5 + 0.5 * (1.0 - wait_time / max_wait)
        else:
            overage = (wait_time - max_wait) / max_wait
            base    = max(-1.0, -0.5 * overage)
        return round(min(1.0, base + (priority - 1) * 0.1), 4)

    def _get_observation(self) -> OPDObservation:
        return OPDObservation(
            current_time=self.current_time,
            waiting_patients=[
                {
                    "patient_id":             p.patient_id,
                    "urgency":                p.urgency.value if hasattr(p.urgency, "value") else str(p.urgency),
                    "arrival_time":           p.arrival_time,
                    "wait_so_far":            round(self.current_time - p.arrival_time, 1),
                    "estimated_consult_time": p.estimated_consult_time,
                }
                for p in self.waiting_patients
            ],
            doctors=[
                {
                    "doctor_id":     d.doctor_id,
                    "name":          d.name,
                    "specialty":     d.specialty,
                    "available_at":  round(d.available_at, 2),
                    "is_free":       d.available_at <= self.current_time,
                    "patients_seen": d.patients_seen,
                }
                for d in self.doctors
            ],
            queue_length=len(self.waiting_patients),
            avg_wait_time=self._avg_wait_time(),
            critical_patients_waiting=sum(
                1 for p in self.waiting_patients
                if (p.urgency.value if hasattr(p.urgency, "value") else p.urgency) == "critical"
            ),
        )

    def _find_patient(self, pid: str) -> Optional[Patient]:
        return next((p for p in self.waiting_patients if p.patient_id == pid), None)

    def _find_doctor(self, did: str) -> Optional[Doctor]:
        return next((d for d in self.doctors if d.doctor_id == did), None)

    def _avg_wait_time(self) -> float:
        if not self.served_patients:
            return 0.0
        return round(sum(p.wait_time for p in self.served_patients) / len(self.served_patients), 2)

    def _is_done(self) -> bool:
        return (
            (len(self.patient_queue) == 0 and len(self.waiting_patients) == 0)
            or self.current_time >= self.config["time_limit"]
        )

    @staticmethod
    def _patient_dict(p: Patient) -> Dict[str, Any]:
        return {
            "patient_id":             p.patient_id,
            "name":                   p.name,
            "urgency":                p.urgency.value if hasattr(p.urgency, "value") else str(p.urgency),
            "arrival_time":           p.arrival_time,
            "estimated_consult_time": p.estimated_consult_time,
            "wait_time":              p.wait_time,
            "served":                 p.served,
            "assigned_doctor":        p.assigned_doctor,
        }

    @staticmethod
    def _doctor_dict(d: Doctor) -> Dict[str, Any]:
        return {
            "doctor_id":     d.doctor_id,
            "name":          d.name,
            "specialty":     d.specialty,
            "available_at":  round(d.available_at, 2),
            "patients_seen": d.patients_seen,
        }