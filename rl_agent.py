# rl_agent.py
"""
A tabular Q-learning agent for hospital OPD scheduling.
State  = (urgency_of_top_patient, num_waiting, num_free_doctors, critical_waiting)
Action = (pick top-urgency patient, pick any free doctor)

This agent LEARNS across episodes — Q-table is updated after every step.
Over multiple runs it improves its policy.
"""

import json
import os
import random
from typing import Optional, Tuple, Dict, Any
from models import OPDObservation, ScheduleAction

URGENCY_RANK = {"critical": 3, "high": 2, "medium": 1, "low": 0}
Q_TABLE_PATH = "/tmp/q_table.json"


def _encode_state(obs: OPDObservation) -> Tuple:
    """Convert observation into a discrete state tuple for Q-table."""
    if not obs.waiting_patients:
        top_urgency = 0
    else:
        top_urgency = URGENCY_RANK.get(obs.waiting_patients[0]["urgency"], 0)

    num_waiting = min(obs.queue_length, 10)          # cap at 10 buckets
    free_doctors = sum(1 for d in obs.doctors if d["is_free"])
    critical = min(obs.critical_patients_waiting, 3)  # cap at 3

    return (top_urgency, num_waiting, free_doctors, critical)


def _get_q_value(q_table: Dict, state: Tuple, action: int) -> float:
    key = str((state, action))
    return q_table.get(key, 0.0)


def _set_q_value(q_table: Dict, state: Tuple, action: int, value: float):
    key = str((state, action))
    q_table[key] = round(value, 6)


def load_q_table() -> Dict:
    if os.path.exists(Q_TABLE_PATH):
        try:
            with open(Q_TABLE_PATH) as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def save_q_table(q_table: Dict):
    try:
        with open(Q_TABLE_PATH, "w") as f:
            json.dump(q_table, f)
    except Exception:
        pass


class QLearningAgent:
    """
    Tabular Q-learning agent.
    Actions:
      0 = assign top-urgency patient to least-busy free doctor
      1 = assign top-urgency patient to earliest-available doctor
      2 = assign second-most-urgent patient to free doctor (if exists)
      3 = NOOP (wait for doctor to free up)
    """

    def __init__(self, alpha: float = 0.1, gamma: float = 0.9, epsilon: float = 0.2):
        self.alpha = alpha      # learning rate
        self.gamma = gamma      # discount factor
        self.epsilon = epsilon  # exploration rate
        self.q_table = load_q_table()
        self.last_state: Optional[Tuple] = None
        self.last_action: Optional[int] = None
        self.episode_rewards = []
        self.total_episodes = self.q_table.get("__meta_episodes__", 0)

    def select_action(self, obs: OPDObservation) -> Tuple[ScheduleAction, int]:
        """Returns (ScheduleAction, action_index)"""
        state = _encode_state(obs)
        self.last_state = state

        # Epsilon-greedy exploration
        if random.random() < self.epsilon:
            action_idx = random.randint(0, 3)
        else:
            # Pick action with highest Q-value
            q_vals = [_get_q_value(self.q_table, state, a) for a in range(4)]
            action_idx = q_vals.index(max(q_vals))

        self.last_action = action_idx
        schedule_action = self._decode_action(action_idx, obs)
        return schedule_action, action_idx

    def update(self, reward: float, next_obs: OPDObservation, done: bool):
        """Q-learning update after receiving reward."""
        if self.last_state is None or self.last_action is None:
            return

        next_state = _encode_state(next_obs)
        old_q = _get_q_value(self.q_table, self.last_state, self.last_action)

        if done:
            target = reward
        else:
            next_q_vals = [_get_q_value(self.q_table, next_state, a) for a in range(4)]
            target = reward + self.gamma * max(next_q_vals)

        new_q = old_q + self.alpha * (target - old_q)
        _set_q_value(self.q_table, self.last_state, self.last_action, new_q)
        self.episode_rewards.append(reward)

    def end_episode(self):
        """Called at end of episode — save Q-table, decay epsilon."""
        self.total_episodes += 1
        self.q_table["__meta_episodes__"] = self.total_episodes
        # Decay exploration rate: agent becomes more confident over time
        self.epsilon = max(0.05, self.epsilon * 0.97)
        save_q_table(self.q_table)
        avg_r = sum(self.episode_rewards) / max(len(self.episode_rewards), 1)
        self.episode_rewards = []
        return avg_r

    def _decode_action(self, action_idx: int, obs: OPDObservation) -> ScheduleAction:
        waiting = obs.waiting_patients
        doctors = obs.doctors
        free_doctors = [d for d in doctors if d["is_free"]]

        if not waiting:
            return ScheduleAction(patient_id="NOOP", doctor_id="NOOP")

        if action_idx == 0:
            # Top urgency → least-busy free doctor
            patient = waiting[0]
            if free_doctors:
                doctor = min(free_doctors, key=lambda d: d["patients_seen"])
            else:
                doctor = min(doctors, key=lambda d: d["available_at"])
            return ScheduleAction(patient_id=patient["patient_id"], doctor_id=doctor["doctor_id"])

        elif action_idx == 1:
            # Top urgency → earliest-available doctor
            patient = waiting[0]
            doctor = min(doctors, key=lambda d: d["available_at"])
            return ScheduleAction(patient_id=patient["patient_id"], doctor_id=doctor["doctor_id"])

        elif action_idx == 2:
            # Second-most-urgent (if exists) → free doctor
            patient = waiting[1] if len(waiting) > 1 else waiting[0]
            if free_doctors:
                doctor = min(free_doctors, key=lambda d: d["patients_seen"])
                return ScheduleAction(patient_id=patient["patient_id"], doctor_id=doctor["doctor_id"])
            return ScheduleAction(patient_id="NOOP", doctor_id="NOOP")

        else:
            # NOOP — wait
            return ScheduleAction(patient_id="NOOP", doctor_id="NOOP")