# server/opd_environment.py
from __future__ import annotations
import logging
import random
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

try:
    from ..models import OPDAction, OPDObservation, OPDState
except ImportError:
    from models import OPDAction, OPDObservation, OPDState

log = logging.getLogger("hospital-opd.env")

URGENCY_PRIORITY = {"critical": 4, "high": 3, "medium": 2, "low": 1}
URGENCY_MAX_WAIT  = {"critical": 5.0, "high": 15.0, "medium": 30.0, "low": 60.0}
CONFIGS = {
    "easy":   {"num_doctors": 4, "num_patients": 10, "emergency_prob": 0.05, "time_limit": 120},
    "medium": {"num_doctors": 3, "num_patients": 20, "emergency_prob": 0.15, "time_limit": 180},
    "hard":   {"num_doctors": 2, "num_patients": 30, "emergency_prob": 0.25, "time_limit": 240},
}


class _Patient:
    def __init__(self, patient_id, name, urgency, arrival_time, consult_time):
        self.patient_id             = patient_id
        self.name                   = name
        self.urgency                = urgency
        self.arrival_time           = arrival_time
        self.estimated_consult_time = consult_time
        self.assigned_doctor        = None
        self.wait_time              = 0.0
        self.served                 = False

    def to_dict(self):
        return {
            "patient_id": self.patient_id, "name": self.name,
            "urgency": self.urgency, "arrival_time": self.arrival_time,
            "estimated_consult_time": self.estimated_consult_time,
            "wait_time": self.wait_time, "served": self.served,
            "assigned_doctor": self.assigned_doctor,
        }


class _Doctor:
    def __init__(self, doctor_id, name, specialty):
        self.doctor_id     = doctor_id
        self.name          = name
        self.specialty     = specialty
        self.available_at  = 0.0
        self.patients_seen = 0

    def to_dict(self):
        return {
            "doctor_id": self.doctor_id, "name": self.name,
            "specialty": self.specialty,
            "available_at": round(self.available_at, 2),
            "patients_seen": self.patients_seen,
        }


class OPDEnvironment:
    """
    Hospital OPD Scheduling environment.
    Compatible with openenv-core create_app() pattern.
    """

    def __init__(self, task_difficulty: str = "easy"):
        if task_difficulty not in CONFIGS:
            raise ValueError(f"task_difficulty must be one of {list(CONFIGS)}")
        self.task_difficulty = task_difficulty
        self.config          = CONFIGS[task_difficulty]
        self._episode_id     = ""
        self._initialized    = False
        self._reset_internal(seed=None)

    # ── OpenEnv API ───────────────────────────────────────────────────────────

    def reset(self, seed: Optional[int] = None,
              task: Optional[str] = None) -> OPDObservation:
        """Reset environment. Returns initial observation."""
        if task and task in CONFIGS:
            self.task_difficulty = task
            self.config          = CONFIGS[task]
        self._reset_internal(seed=seed)
        return self._observation()

    def step(self, action: OPDAction) -> Tuple[OPDObservation, float, bool, Dict]:
        """Take one scheduling step."""
        if not self._initialized:
            raise RuntimeError("Call reset() first")

        reward = 0.0
        info: Dict[str, Any] = {}
        pid    = action.patient_id
        did    = action.doctor_id

        if pid == "NOOP" or did == "NOOP":
            free   = [d for d in self._doctors if d.available_at <= self._time]
            reward = -0.05 if (self._waiting and free) else 0.0
            info["action"] = "NOOP"
        else:
            pat = next((p for p in self._waiting if p.patient_id == pid), None)
            doc = next((d for d in self._doctors  if d.doctor_id  == did), None)
            if pat is None:
                reward = -0.1
                info["error"] = f"Patient '{pid}' not found"
            elif doc is None:
                reward = -0.1
                info["error"] = f"Doctor '{did}' not found"
            elif doc.available_at > self._time + 0.01:
                reward = -0.05
                info["error"] = f"Doctor {did} not yet available"
            else:
                wait              = max(0.0, self._time - pat.arrival_time)
                pat.wait_time     = wait
                pat.assigned_doctor = did
                pat.served        = True
                doc.available_at  = max(doc.available_at, self._time) + pat.estimated_consult_time
                doc.patients_seen += 1
                self._waiting     = [p for p in self._waiting if p.patient_id != pid]
                self._served.append(pat)
                reward            = self._reward(pat.urgency, wait)
                self._total_reward += reward
                info["assigned"]  = f"{pid}→{did} wait={wait:.1f}min"

        self._time       += 5.0
        self._step_count += 1
        self._advance_arrivals()
        if self._rng.random() < self.config["emergency_prob"]:
            self._add_emergency()

        obs  = self._observation()
        done = self._is_done()
        info.update({"step": self._step_count, "served": len(self._served),
                     "waiting": len(self._waiting), "total_reward": round(self._total_reward, 4)})
        return obs, round(reward, 4), done, info

    @property
    def state(self) -> OPDState:
        """Full environment state."""
        return OPDState(
            episode_id=self._episode_id,
            current_time=self._time,
            step_count=self._step_count,
            total_reward=round(self._total_reward, 4),
            task_difficulty=self.task_difficulty,
            seed=self._seed,
            served_patients_count=len(self._served),
            queue_remaining=len(self._queue),
            avg_wait_time=self._avg_wait(),
            critical_waiting=sum(1 for p in self._waiting if p.urgency == "critical"),
            doctors=[d.to_dict() for d in self._doctors],
            waiting_patients=[p.to_dict() for p in self._waiting],
            config=self.config,
        )

    # ── Grading ───────────────────────────────────────────────────────────────

    def grade(self) -> Dict[str, Any]:
        served  = self._served
        waiting = self._waiting
        if not served:
            return {"score": 0.0, "reward": 0.0, "patients_served": 0,
                    "patients_unserved": len(waiting)}

        total = len(served) + len(waiting)
        if self.task_difficulty == "hard":
            sh  = [p for p in served  if p.urgency in ("critical","high")]
            th  = sh + [p for p in waiting if p.urgency in ("critical","high")]
            tp  = len(sh) / max(len(th), 1)
        else:
            tp  = len(served) / max(total, 1)

        avg_w   = self._avg_wait()
        ws      = max(0.0, 1.0 - avg_w / 60.0)
        crit    = [p for p in served if p.urgency == "critical"]
        cs      = (sum(1 for p in crit if p.wait_time <= 5) / len(crit)) if crit else 1.0
        per_doc = [d.patients_seen for d in self._doctors]
        if len(per_doc) > 1:
            mean = sum(per_doc) / len(per_doc)
            std  = (sum((x-mean)**2 for x in per_doc) / len(per_doc)) ** 0.5
            bs   = max(0.0, 1.0 - std / 10.0)
        else:
            bs = 1.0

        score = round(min(1.0, 0.30*tp + 0.30*ws + 0.25*cs + 0.15*bs), 4)
        return {
            "score": score, "reward": score,
            "throughput": round(tp, 4), "wait_score": round(ws, 4),
            "critical_compliance": round(cs, 4), "load_balance": round(bs, 4),
            "avg_wait_minutes": round(avg_w, 2),
            "patients_served": len(served), "patients_unserved": len(waiting),
            "total_env_reward": round(self._total_reward, 4),
            "served_by_urgency": self._count_urgency(served),
            "unserved_by_urgency": self._count_urgency(waiting),
            "doctor_stats": [{"id": d.doctor_id, "name": d.name,
                               "patients_seen": d.patients_seen} for d in self._doctors],
        }

    # ── Private ───────────────────────────────────────────────────────────────

    def _reset_internal(self, seed):
        self._seed        = seed if seed is not None else int(time.time()*1000) % 999983
        self._rng         = random.Random(self._seed)
        self._time        = 0.0
        self._step_count  = 0
        self._total_reward = 0.0
        self._served: List[_Patient]  = []
        self._waiting: List[_Patient] = []
        self._doctors: List[_Doctor]  = []
        self._queue:   List[_Patient] = []
        self._episode_id = str(uuid.uuid4())
        self._init_doctors()
        self._queue = self._gen_patients()
        self._advance_arrivals()
        self._initialized = True

    def _init_doctors(self):
        specs  = ["General","Cardiology","Orthopedics","Pediatrics","Neurology"]
        names  = ["Sharma","Reddy","Patel","Nair","Iyer","Mehta","Singh","Kumar"]
        self._doctors = [
            _Doctor(f"D{i+1}", f"Dr. {names[i%len(names)]}", specs[i%len(specs)])
            for i in range(self.config["num_doctors"])
        ]

    def _gen_patients(self):
        uc = ["low","medium","high","critical"]
        uw = [0.50, 0.30,   0.15,  0.05]
        cr = {"low":(5,15),"medium":(10,20),"high":(15,30),"critical":(20,40)}
        ps = []
        for i in range(self.config["num_patients"]):
            u     = self._rng.choices(uc, weights=uw)[0]
            lo,hi = cr[u]
            ps.append(_Patient(
                f"P{i+1:03d}", f"Patient_{i+1}", u,
                round(self._rng.uniform(0, self.config["time_limit"]*0.8), 1),
                round(self._rng.uniform(lo, hi), 1),
            ))
        return sorted(ps, key=lambda p: p.arrival_time)

    def _advance_arrivals(self):
        arrived     = [p for p in self._queue if p.arrival_time <= self._time]
        self._queue = [p for p in self._queue if p.arrival_time >  self._time]
        self._waiting.extend(arrived)
        self._waiting.sort(key=lambda p: (-URGENCY_PRIORITY.get(p.urgency,0), p.arrival_time))

    def _add_emergency(self):
        self._waiting.insert(0, _Patient(
            f"E{self._step_count:03d}", f"Emergency_{self._step_count}",
            "critical", self._time,
            round(self._rng.uniform(20, 40), 1),
        ))

    def _reward(self, urgency: str, wait: float) -> float:
        mw = URGENCY_MAX_WAIT.get(urgency, 60.0)
        pr = URGENCY_PRIORITY.get(urgency, 1)
        b  = (0.5 + 0.5*(1-wait/mw)) if wait <= mw else max(-1.0, -0.5*((wait-mw)/mw))
        return round(min(1.0, b + (pr-1)*0.1), 4)

    def _observation(self) -> OPDObservation:
        return OPDObservation(
            current_time=self._time,
            waiting_patients=[{
                "patient_id": p.patient_id, "urgency": p.urgency,
                "arrival_time": p.arrival_time,
                "wait_so_far": round(self._time - p.arrival_time, 1),
                "estimated_consult_time": p.estimated_consult_time,
            } for p in self._waiting],
            doctors=[{
                "doctor_id": d.doctor_id, "name": d.name, "specialty": d.specialty,
                "available_at": round(d.available_at, 2),
                "is_free": d.available_at <= self._time,
                "patients_seen": d.patients_seen,
            } for d in self._doctors],
            queue_length=len(self._waiting),
            avg_wait_time=self._avg_wait(),
            critical_patients_waiting=sum(1 for p in self._waiting if p.urgency=="critical"),
            episode_id=self._episode_id,
        )

    def _avg_wait(self):
        if not self._served: return 0.0
        return round(sum(p.wait_time for p in self._served)/len(self._served), 2)

    def _is_done(self):
        return (not self._queue and not self._waiting) or self._time >= self.config["time_limit"]

    @staticmethod
    def _count_urgency(patients):
        c = {"critical":0,"high":0,"medium":0,"low":0}
        for p in patients:
            if p.urgency in c: c[p.urgency] += 1
        return c