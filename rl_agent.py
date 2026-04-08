# rl_agent.py
import json, os, random
from typing import Optional, Tuple, Dict
from models import OPDObservation, ScheduleAction

URGENCY_RANK = {"critical": 3, "high": 2, "medium": 1, "low": 0}
Q_TABLE_PATH = "./q_table.json"   # ← FIXED: project folder, not /tmp
import threading
_q_lock = threading.Lock()

# In save_q_table():
def save_q_table(q: Dict):
    with _q_lock:
        try:
            with open(Q_TABLE_PATH, "w") as f:
                json.dump(q, f)
        except Exception as e:
            logging.getLogger("rl_agent").warning(f"Could not save Q-table: {e}")

# In load_q_table():
def load_q_table() -> Dict:
    with _q_lock:
        if os.path.exists(Q_TABLE_PATH):
            try:
                with open(Q_TABLE_PATH) as f:
                    return json.load(f)
            except Exception:
                pass
    return {}

def _encode_state(obs: OPDObservation) -> Tuple:
    if not obs.waiting_patients:
        return (0, 0, 0, 0)
    top_urgency = URGENCY_RANK.get(obs.waiting_patients[0]["urgency"], 0)
    num_waiting  = min(obs.queue_length, 10)
    free_doctors = sum(1 for d in obs.doctors if d["is_free"])
    critical      = min(obs.critical_patients_waiting, 3)
    return (top_urgency, num_waiting, free_doctors, critical)


def _get_q(q: Dict, state: Tuple, action: int) -> float:
    return q.get(str((state, action)), 0.0)


def _set_q(q: Dict, state: Tuple, action: int, val: float):
    q[str((state, action))] = round(val, 6)


def load_q_table() -> Dict:
    if os.path.exists(Q_TABLE_PATH):
        try:
            with open(Q_TABLE_PATH) as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def save_q_table(q: Dict):
    try:
        with open(Q_TABLE_PATH, "w") as f:
            json.dump(q, f)
    except Exception:
        pass


class QLearningAgent:
    """
    Actions:
      0 = top-urgency patient → least-busy FREE doctor (skip busy ones)
      1 = top-urgency patient → soonest-available doctor (even if not free yet)
      2 = second-most-urgent → free doctor
      3 = NOOP only when NO doctors are free
    """

    def __init__(self, alpha=0.1, gamma=0.9, epsilon=0.3):
        self.alpha   = alpha
        self.gamma   = gamma
        self.epsilon = epsilon
        self.q_table = load_q_table()
        self.last_state  = None
        self.last_action = None
        self.episode_rewards = []
        self.total_episodes  = self.q_table.get("__meta__", 0)

    def select_action(self, obs: OPDObservation) -> Tuple[ScheduleAction, int]:
        state = _encode_state(obs)
        self.last_state = state

        free_doctors = [d for d in obs.doctors if d["is_free"]]

        # ── Hard rule: NEVER choose NOOP when doctors are free and patients wait ──
        if obs.waiting_patients and free_doctors:
            # Force action 0 or 1 — never 2 or 3 when we CAN act
            forced_actions = [0, 1]
            if random.random() < self.epsilon:
                action_idx = random.choice(forced_actions)
            else:
                q_vals = [_get_q(self.q_table, state, a) for a in forced_actions]
                action_idx = forced_actions[q_vals.index(max(q_vals))]
        else:
            if random.random() < self.epsilon:
                action_idx = random.randint(0, 3)
            else:
                q_vals = [_get_q(self.q_table, state, a) for a in range(4)]
                action_idx = q_vals.index(max(q_vals))

        self.last_action = action_idx
        return self._decode_action(action_idx, obs), action_idx

    def update(self, reward: float, next_obs: OPDObservation, done: bool):
        if self.last_state is None:
            return
        ns = _encode_state(next_obs)
        old = _get_q(self.q_table, self.last_state, self.last_action)
        target = reward if done else reward + self.gamma * max(
            _get_q(self.q_table, ns, a) for a in range(4)
        )
        _set_q(self.q_table, self.last_state, self.last_action,
               old + self.alpha * (target - old))
        self.episode_rewards.append(reward)

    def end_episode(self) -> float:
        self.total_episodes += 1
        self.q_table["__meta__"] = self.total_episodes
        # Decay epsilon — agent explores less as it gains experience
        self.epsilon = max(0.05, self.epsilon * 0.95)
        save_q_table(self.q_table)
        avg = sum(self.episode_rewards) / max(len(self.episode_rewards), 1)
        self.episode_rewards = []
        return avg

    def _decode_action(self, idx: int, obs: OPDObservation) -> ScheduleAction:
        waiting      = obs.waiting_patients
        free_doctors = [d for d in obs.doctors if d["is_free"]]

        if not waiting:
            return ScheduleAction(patient_id="NOOP", doctor_id="NOOP")

        if idx == 0:
            # Most urgent → least-busy FREE doctor
            if not free_doctors:
                return ScheduleAction(patient_id="NOOP", doctor_id="NOOP")
            patient = waiting[0]
            doctor  = min(free_doctors, key=lambda d: d["patients_seen"])
            return ScheduleAction(patient_id=patient["patient_id"],
                                  doctor_id=doctor["doctor_id"])

        elif idx == 1:
            # Most urgent → soonest-available (may not be free yet — env handles penalty)
            patient = waiting[0]
            doctor  = min(obs.doctors, key=lambda d: d["available_at"])
            # Only assign if reasonably soon (within 10 min), else NOOP
            if doctor["available_at"] - obs.current_time > 10:
                return ScheduleAction(patient_id="NOOP", doctor_id="NOOP")
            return ScheduleAction(patient_id=patient["patient_id"],
                                  doctor_id=doctor["doctor_id"])

        elif idx == 2:
            patient = waiting[1] if len(waiting) > 1 else waiting[0]
            if free_doctors:
                doctor = min(free_doctors, key=lambda d: d["patients_seen"])
                return ScheduleAction(patient_id=patient["patient_id"],
                                      doctor_id=doctor["doctor_id"])
            return ScheduleAction(patient_id="NOOP", doctor_id="NOOP")

        else:
            return ScheduleAction(patient_id="NOOP", doctor_id="NOOP")