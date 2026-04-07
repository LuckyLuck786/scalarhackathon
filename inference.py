# inference.py
"""
Main inference script for the Hospital OPD Scheduling environment.
Produces stdout logs in the required [START]/[STEP]/[END] format.
MUST be named inference.py and placed in root directory.
"""

import json
import sys
import os
from environment import HospitalOPDEnvironment
from agent import get_action
from graders import grade_episode
from tasks import TASKS

def run_task(task: dict):
    difficulty = task["difficulty"]
    task_id = task["task_id"]

    env = HospitalOPDEnvironment(task_difficulty=difficulty, seed=42)
    obs, info = env.reset()

    # ── [START] log ──────────────────────────────────────────────────────────
    print(json.dumps({
        "type": "[START]",
        "task_id": task_id,
        "difficulty": difficulty,
        "config": env.config,
        "initial_observation": obs.dict()
    }), flush=True)

    done = False
    step_num = 0

    while not done:
        # Get action from agent (LLM + greedy fallback)
        use_llm = os.environ.get("API_BASE_URL") is not None
        action = get_action(obs, use_llm=use_llm)

        if action is None:
            # No action possible — advance time
            from models import ScheduleAction
            action = ScheduleAction(patient_id="NOOP", doctor_id="NOOP")

        obs, reward, done, step_info = env.step(action)
        step_num += 1

        # ── [STEP] log ───────────────────────────────────────────────────────
        print(json.dumps({
            "type": "[STEP]",
            "step": step_num,
            "task_id": task_id,
            "action": action.dict(),
            "reward": reward,
            "done": done,
            "observation": obs.dict(),
            "info": step_info
        }), flush=True)

    # Grade the episode
    grade = grade_episode(env)

    # ── [END] log ────────────────────────────────────────────────────────────
    print(json.dumps({
        "type": "[END]",
        "task_id": task_id,
        "difficulty": difficulty,
        "score": grade["score"],
        "reward": grade["reward"],
        "details": grade
    }), flush=True)

    return grade


def main():
    print(f"[INFO] Starting Hospital OPD Inference", flush=True)
    print(f"[INFO] MODEL_NAME={os.environ.get('MODEL_NAME', 'not set')}", flush=True)
    print(f"[INFO] API_BASE_URL={os.environ.get('API_BASE_URL', 'not set')}", flush=True)

    all_scores = []
    for task in TASKS:
        print(f"\n[INFO] Running task: {task['task_id']}", flush=True)
        grade = run_task(task)
        all_scores.append(grade["score"])
        print(f"[INFO] Task {task['task_id']} score: {grade['score']}", flush=True)

    avg_score = sum(all_scores) / len(all_scores)
    print(f"\n[INFO] All tasks complete. Average score: {avg_score:.4f}", flush=True)
    return avg_score


if __name__ == "__main__":
    score = main()
    sys.exit(0 if score > 0 else 1)