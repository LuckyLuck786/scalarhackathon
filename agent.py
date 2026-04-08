# agent.py
"""
Hybrid agent: tries LLM first, falls back to Q-learning RL agent.
The RL agent learns and improves across episodes via Q-table.
"""

import os
import json
from openai import OpenAI
from models import OPDObservation, ScheduleAction
from rl_agent import QLearningAgent
from typing import Optional, Tuple
from rl_agent import _encode_state as _encode_state_for_rl

MODEL_NAME = os.environ.get("MODEL_NAME", "gpt-4o-mini")

# One global RL agent instance — persists across episodes in same process
_rl_agent: Optional[QLearningAgent] = None


def get_rl_agent() -> QLearningAgent:
    global _rl_agent
    if _rl_agent is None:
        _rl_agent = QLearningAgent(alpha=0.1, gamma=0.9, epsilon=0.2)
    return _rl_agent


def get_llm_client() -> Optional[OpenAI]:
    base_url = os.environ.get("API_BASE_URL", "").strip()
    api_key = os.environ.get("HF_TOKEN", os.environ.get("OPENAI_API_KEY", "sk-placeholder")).strip()
    if not base_url:
        return None
    try:
        return OpenAI(base_url=base_url, api_key=api_key)
    except Exception:
        return None


# agent.py (FIXED — safe LLM + guaranteed fallback)

def llm_schedule(obs: OPDObservation, client: OpenAI) -> Optional[ScheduleAction]:
    if not obs.waiting_patients:
        return None

    free_doctors = [d for d in obs.doctors if d["is_free"]]
    if not free_doctors:
        return None

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": "Respond ONLY with JSON."}],
            max_tokens=80,
            temperature=0.0,
        )

        if not response or not response.choices:
            return None

        text = response.choices[0].message.content
        if not text:
            return None

        text = text.strip().replace("```json", "").replace("```", "").strip()

        data = json.loads(text)

        if "patient_id" not in data or "doctor_id" not in data:
            return None

        return ScheduleAction(
            patient_id=data["patient_id"],
            doctor_id=data["doctor_id"]
        )

    except Exception:
        return None  # SAFE fallback


# In get_action(), replace the LLM branch:
def get_action(obs: OPDObservation) -> Tuple[ScheduleAction, int]:
    rl = get_rl_agent()
    client = get_llm_client()

    # Try LLM
    if client is not None:
        action = llm_schedule(obs, client)

        if action is not None:
            rl.last_state = _encode_state_for_rl(obs)
            rl.last_action = 0
            return action, 0

    # ✅ GUARANTEED RL fallback
    try:
        action, action_idx = rl.select_action(obs)
        return action, action_idx
    except Exception:
        # LAST RESORT (never crash)
        return ScheduleAction(patient_id="NOOP", doctor_id="NOOP"), 3
    
    
def update_rl(reward: float, next_obs: OPDObservation, done: bool):
    """Update Q-learning after each step."""
    rl = get_rl_agent()
    rl.update(reward, next_obs, done)


def end_episode() -> float:
    """End of episode — save Q-table and return avg reward."""
    rl = get_rl_agent()
    return rl.end_episode()