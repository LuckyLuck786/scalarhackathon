# inference.py
"""
Inference script for Hospital OPD Scheduling Environment.

STDOUT FORMAT (exact match required):
  [START] task=<task_id> env=hospital-opd model=<model_name>
  [STEP]  step=<n> action=<patient_id>-><doctor_id> reward=<0.00> done=<true|false> error=<msg|null>
  [END]   success=<true|false> steps=<n> score=<0.000> rewards=<r1,r2,...>

Each task score is in [0.0, 1.0].
"""

import os
import sys
from typing import List, Optional

from environment import HospitalOPDEnvironment
from agent import get_action, update_rl, end_episode
from graders import grade_episode
from tasks import TASKS
from models import ScheduleAction

MODEL_NAME = os.environ.get("MODEL_NAME", "gpt-4o-mini")
API_BASE_URL = os.environ.get("API_BASE_URL", "").strip()
BENCHMARK = "hospital-opd"

# ── Logging helpers (exact format required by hackathon) ─────────────────────

def log_start(task: str, env: str, model: str):
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]):
    error_val = error if error else "null"
    done_val = str(done).lower()
    print(
        f"[STEP] step={step} action={action} reward={reward:.2f} done={done_val} error={error_val}",
        flush=True,
    )


def log_end(success: bool, steps: int, score: float, rewards: List[float]):
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(
        f"[END] success={str(success).lower()} steps={steps} score={score:.3f} rewards={rewards_str}",
        flush=True,
    )


# ── Single task runner ───────────────────────────────────────────────────────

def run_task(task: dict) -> float:
    difficulty = task["difficulty"]
    task_id = task["task_id"]

    # Dynamic seed = different patients/scenarios every run
    env = HospitalOPDEnvironment(task_difficulty=difficulty)
    obs, info = env.reset()

    log_start(task=task_id, env=BENCHMARK, model=MODEL_NAME)

    rewards: List[float] = []
    steps_taken = 0
    done = False
    success = False

    try:
        while not done:
            # Get action from LLM (if available) or RL agent
            action, source = get_action(obs)
            action_str = f"{action.patient_id}->{action.doctor_id}"

            obs_next, reward, done, step_info = env.step(action)
            steps_taken += 1

            # Update Q-learning agent
            update_rl(reward, obs_next, done)

            error_msg = step_info.get("error") or step_info.get("warning")

            log_step(
                step=steps_taken,
                action=action_str,
                reward=reward,
                done=done,
                error=error_msg,
            )

            rewards.append(reward)
            obs = obs_next

    except Exception as exc:
        print(f"[DEBUG] Exception during episode: {exc}", flush=True)
    finally:
        # Save Q-table, decay epsilon
        avg_ep_reward = end_episode()

        grade = grade_episode(env)
        score = grade["score"]
        success = score >= task.get("reward_threshold", 0.4)
        # Print Q-table size so you can see it growing across runs
        from rl_agent import load_q_table
        qt = load_q_table()
        learned_states = len([k for k in qt if not k.startswith('"__')])
        print(f"[INFO] Q-table has {learned_states} learned state-action pairs after this episode", flush=True)
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)

        print(
            f"[INFO] task={task_id} score={score:.4f} served={grade['patients_served']} "
            f"unserved={grade['patients_unserved']} avg_wait={grade['avg_wait_minutes']}min "
            f"critical_compliance={grade['critical_compliance']} rl_avg_reward={avg_ep_reward:.4f}",
            flush=True,
        )

    return score


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    print(f"[INFO] Hospital OPD Inference Script", flush=True)
    print(f"[INFO] MODEL={MODEL_NAME} | API_BASE={'SET' if API_BASE_URL else 'NOT SET — using RL agent'}", flush=True)

    all_scores = []
    for task in TASKS:
        score = run_task(task)
        all_scores.append(score)

    avg = sum(all_scores) / len(all_scores)
    print(f"[INFO] All tasks complete | Average score: {avg:.4f}", flush=True)
    return avg


if __name__ == "__main__":
    result = main()
    sys.exit(0 if result > 0 else 1)