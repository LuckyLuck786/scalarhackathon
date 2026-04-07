# agent.py
"""
The inference agent. Uses:
1. OpenAI client (pointed at any LLM via API_BASE_URL + MODEL_NAME)
2. A rule-based RL fallback using greedy priority scheduling
"""

import os
import json
from openai import OpenAI
from models import OPDObservation, ScheduleAction
from typing import Optional

# ── OpenAI client setup ──────────────────────────────────────────────────────
def get_llm_client() -> OpenAI:
    return OpenAI(
        base_url=os.environ.get("API_BASE_URL", "https://api.openai.com/v1"),
        api_key=os.environ.get("HF_TOKEN", os.environ.get("OPENAI_API_KEY", "sk-placeholder")),
    )

MODEL_NAME = os.environ.get("MODEL_NAME", "gpt-4o-mini")

# ── LLM-based scheduling decision ────────────────────────────────────────────
def llm_schedule(obs: OPDObservation, client: OpenAI) -> Optional[ScheduleAction]:
    """Ask the LLM to pick which patient to assign to which doctor."""

    if not obs.waiting_patients:
        return None

    free_doctors = [d for d in obs.doctors if d["is_free"]]
    if not free_doctors:
        return None

    prompt = f"""You are an expert hospital scheduling AI.
Current time: {obs.current_time} minutes.
Waiting patients (sorted by urgency):
{json.dumps(obs.waiting_patients, indent=2)}

Available doctors:
{json.dumps(free_doctors, indent=2)}

Rules:
- CRITICAL patients MUST be seen within 5 minutes of arrival
- HIGH urgency within 15 minutes
- Prefer assigning the most urgent patient to the next available doctor
- Consider estimated_consult_time for load balancing

Respond ONLY with a JSON object like:
{{"patient_id": "P001", "doctor_id": "D1"}}
No explanation, no markdown, just the JSON."""

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=100,
            temperature=0.0
        )
        text = response.choices[0].message.content.strip()
        # Strip markdown fences if present
        text = text.replace("```json", "").replace("```", "").strip()
        data = json.loads(text)
        return ScheduleAction(patient_id=data["patient_id"], doctor_id=data["doctor_id"])
    except Exception as e:
        print(f"[LLM fallback due to error: {e}]")
        return greedy_schedule(obs)


# ── Greedy RL-style fallback ──────────────────────────────────────────────────
URGENCY_PRIORITY = {"critical": 4, "high": 3, "medium": 2, "low": 1}

def greedy_schedule(obs: OPDObservation) -> Optional[ScheduleAction]:
    """
    Greedy policy: assign highest-urgency patient to the doctor
    who becomes available soonest.
    """
    if not obs.waiting_patients:
        return None

    free_doctors = [d for d in obs.doctors if d["is_free"]]
    if not free_doctors:
        # Pick soonest-available doctor
        free_doctors = sorted(obs.doctors, key=lambda d: d["available_at"])[:1]

    # Pick most urgent patient (list is already sorted by urgency)
    best_patient = obs.waiting_patients[0]

    # Pick doctor with fewest patients seen (load balance)
    best_doctor = min(free_doctors, key=lambda d: d["patients_seen"])

    return ScheduleAction(
        patient_id=best_patient["patient_id"],
        doctor_id=best_doctor["doctor_id"]
    )


def get_action(obs: OPDObservation, use_llm: bool = True) -> Optional[ScheduleAction]:
    if use_llm:
        client = get_llm_client()
        return llm_schedule(obs, client)
    else:
        return greedy_schedule(obs)