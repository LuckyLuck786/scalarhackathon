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


def llm_schedule(obs: OPDObservation, client: OpenAI) -> Optional[ScheduleAction]:
    """Ask LLM to make scheduling decision."""
    if not obs.waiting_patients:
        return None

    free_doctors = [d for d in obs.doctors if d["is_free"]]
    if not free_doctors:
        return None

    prompt = f"""You are a hospital scheduling AI for a busy Indian OPD.
Current time: {obs.current_time} minutes into the OPD session.

Waiting patients (sorted by urgency, most urgent first):
{json.dumps(obs.waiting_patients[:5], indent=2)}

Available doctors right now:
{json.dumps(free_doctors, indent=2)}

Critical rules:
- CRITICAL patients must be seen within 5 minutes of arrival — prioritize them ALWAYS
- HIGH urgency: within 15 minutes
- MEDIUM urgency: within 30 minutes
- Assign the most urgent patient to the doctor with fewest patients_seen (load balance)

Respond ONLY with a valid JSON object — no explanation, no markdown:
{{"patient_id": "P001", "doctor_id": "D1"}}"""

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=80,
            temperature=0.0,
        )
        text = response.choices[0].message.content.strip()
        text = text.replace("```json", "").replace("```", "").strip()
        data = json.loads(text)
        return ScheduleAction(patient_id=data["patient_id"], doctor_id=data["doctor_id"])
    except Exception as e:
        return None  # silent fallback to RL


def get_action(obs: OPDObservation) -> Tuple[ScheduleAction, int]:
    """
    Returns (ScheduleAction, action_source)
    action_source: 0=LLM, 1=RL
    """
    rl = get_rl_agent()

    # Try LLM first if API_BASE_URL is set
    client = get_llm_client()
    if client is not None:
        action = llm_schedule(obs, client)
        if action is not None:
            # Still update RL agent state tracking (without overriding LLM action)
            rl.last_state = None  # don't update Q-table for LLM decisions
            return action, 0

    # Fall back to RL agent
    action, action_idx = rl.select_action(obs)
    return action, 1


def update_rl(reward: float, next_obs: OPDObservation, done: bool):
    """Update Q-learning after each step."""
    rl = get_rl_agent()
    rl.update(reward, next_obs, done)


def end_episode() -> float:
    """End of episode — save Q-table and return avg reward."""
    rl = get_rl_agent()
    return rl.end_episode()