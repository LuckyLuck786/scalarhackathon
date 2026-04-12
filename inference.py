# inference.py
"""
Inference script for Hospital OPD Scheduling.
Runs from project root. Imports from server/ package.

STDOUT FORMAT (exact — required by hackathon judges):
  [START] task=<task_id> env=hospital-opd model=<model_name>
  [STEP]  step=<n> action=<pid>-><did> reward=<0.00> done=<true|false> error=<msg|null>
  [END]   success=<true|false> steps=<n> score=<0.000> rewards=<r1,r2,...>
"""
from __future__ import annotations
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

# ── Fix import path so server/ package is found when run as subprocess ────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from server.opd_environment import OPDEnvironment, CONFIGS
from models import OPDAction

# ── RL agent (optional — graceful fallback if missing) ────────────────────────
try:
    from rl_agent import QLearningAgent
    _rl_available = True
except ImportError:
    _rl_available = False

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_NAME   = os.environ.get("MODEL_NAME",   "gpt-4o-mini")
API_BASE_URL = os.environ.get("API_BASE_URL", "").strip()
HF_TOKEN     = os.environ.get("HF_TOKEN",     "").strip()
BENCHMARK    = "hospital-opd"

TASKS = [
    {"task_id": "opd_easy",   "difficulty": "easy",   "reward_threshold": 0.6},
    {"task_id": "opd_medium", "difficulty": "medium",  "reward_threshold": 0.5},
    {"task_id": "opd_hard",   "difficulty": "hard",    "reward_threshold": 0.4},
]

# ── Hackathon-required stdout helpers ─────────────────────────────────────────

def log_start(task: str, model: str):
    print(f"[START] task={task} env={BENCHMARK} model={model}", flush=True)

def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]):
    print(
        f"[STEP] step={step} action={action} reward={reward:.2f} "
        f"done={str(done).lower()} error={error if error else 'null'}",
        flush=True,
    )

def log_end(success: bool, steps: int, score: float, rewards: List[float]):
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(
        f"[END] success={str(success).lower()} steps={steps} "
        f"score={score:.3f} rewards={rewards_str}",
        flush=True,
    )

# ── LLM agent (OpenAI client — required by hackathon) ─────────────────────────

def _get_llm_client():
    if not API_BASE_URL:
        return None
    try:
        from openai import OpenAI
        api_key = HF_TOKEN or os.environ.get("OPENAI_API_KEY", "sk-placeholder")
        return OpenAI(base_url=API_BASE_URL, api_key=api_key)
    except Exception:
        return None

def _llm_action(obs: Dict, client) -> Optional[Tuple[str, str]]:
    import json
    waiting  = obs.get("waiting_patients", [])
    free_drs = [d for d in obs.get("doctors", []) if d.get("is_free")]
    if not waiting or not free_drs:
        return None
    prompt = (
        f"Hospital OPD. Time={obs.get('current_time',0):.0f}min. "
        f"Waiting (most urgent first): {json.dumps(waiting[:4])}. "
        f"Free doctors: {json.dumps(free_drs)}. "
        "Rules: CRITICAL patients must be seen within 5 min. "
        "Assign most urgent patient to least-busy free doctor. "
        'Respond ONLY with JSON: {"patient_id":"P001","doctor_id":"D1"}'
    )
    try:
        r    = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=60, temperature=0.0,
        )
        text = r.choices[0].message.content.strip().replace("```json","").replace("```","")
        import json as _json
        d = _json.loads(text)
        return d["patient_id"], d["doctor_id"]
    except Exception:
        return None

# ── Greedy fallback agent ─────────────────────────────────────────────────────

def _greedy_action(obs: Dict) -> Tuple[str, str]:
    waiting  = obs.get("waiting_patients", [])
    free_drs = [d for d in obs.get("doctors", []) if d.get("is_free")]
    if not waiting or not free_drs:
        return "NOOP", "NOOP"
    patient = waiting[0]
    doctor  = min(free_drs, key=lambda d: d.get("patients_seen", 0))
    return patient["patient_id"], doctor["doctor_id"]

# ── RL agent wrapper ──────────────────────────────────────────────────────────

_rl_agent = None

def _get_rl() -> Optional[Any]:
    global _rl_agent
    if not _rl_available:
        return None
    if _rl_agent is None:
        _rl_agent = QLearningAgent(alpha=0.1, gamma=0.9, epsilon=0.2)
    return _rl_agent

def _rl_action(obs: Dict) -> Tuple[str, str]:
    rl = _get_rl()
    if rl is None:
        return _greedy_action(obs)
    action_dict, _ = rl.select_action(obs)
    return action_dict.get("patient_id", "NOOP"), action_dict.get("doctor_id", "NOOP")

def _get_action(obs: Dict, client) -> Tuple[str, str]:
    """Try LLM → RL → greedy, in that order."""
    if client:
        result = _llm_action(obs, client)
        if result:
            return result
    return _rl_action(obs)

# ── ASCII report helpers ──────────────────────────────────────────────────────

def _bar(v: float, w: int = 20) -> str:
    f = round(max(0.0, min(1.0, v)) * w)
    return "█" * f + "░" * (w - f)

def _print_task_table(grade: Dict, task_id: str, steps: int):
    w  = 60
    ln = "─" * w
    s  = grade.get("score", 0)
    diff = grade.get("difficulty", task_id)
    print(f"\n┌{ln}┐")
    print(f"│  {'TASK: ' + task_id.upper():^{w-2}}│")
    print(f"│  {'Difficulty: ' + diff.upper() + '  |  Steps: ' + str(steps):^{w-2}}│")
    print(f"├{ln}┤")
    print(f"│  {'Score':<18} {_bar(s)} {s*100:5.1f}%           │")
    print(f"│  {'Throughput':<18} {_bar(grade.get('throughput',0))} {grade.get('throughput',0)*100:5.1f}%           │")
    print(f"│  {'Wait Score':<18} {_bar(grade.get('wait_score',0))} {grade.get('wait_score',0)*100:5.1f}%           │")
    print(f"│  {'Crit.Compliance':<18} {_bar(grade.get('critical_compliance',0))} {grade.get('critical_compliance',0)*100:5.1f}%           │")
    print(f"│  {'Avg Wait':<18} {'':20} {grade.get('avg_wait_minutes',0):5.1f}min           │")
    print(f"│  {'Served':<18} {'':20} {grade.get('patients_served',0):>4} / {grade.get('patients_served',0)+grade.get('patients_unserved',0):>4}           │")
    print(f"└{ln}┘")

def _print_final_table(grades: List[Dict], scores: List[float], ids: List[str]):
    w   = 60
    avg = sum(scores) / len(scores)
    print(f"\n╔{'═'*w}╗")
    print(f"║  {'HOSPITAL OPD — FINAL REPORT':^{w-2}}║")
    print(f"╠{'═'*w}╣")
    print(f"║  {'TASK':<18}{'SCORE':>7}{'SERVED':>8}{'WAIT':>8}{'CRIT%':>8}{'STATUS':>9}  ║")
    for g, sc, tid in zip(grades, scores, ids):
        ok  = "PASS" if sc >= g.get("threshold", 0.4) else "FAIL"
        print(
            f"║  {tid:<18}{sc:>6.3f}"
            f"{g.get('patients_served',0):>8}"
            f"{g.get('avg_wait_minutes',0):>7.1f}m"
            f"{g.get('critical_compliance',0)*100:>7.0f}%"
            f"  {ok:>8}  ║"
        )
    print(f"╠{'═'*w}╣")
    print(f"║  {'Average':<18}{avg:>6.3f}{'':>42}║")
    print(f"║  {'Overall':<18} {_bar(avg, 30):<32}║")
    print(f"╚{'═'*w}╝\n")

# ── Single task runner ────────────────────────────────────────────────────────

def run_task(task: Dict) -> Tuple[float, Dict]:
    tid  = task["task_id"]
    diff = task["difficulty"]

    env = OPDEnvironment(task_difficulty=diff)
    # reset() returns OPDObservation — convert to dict for uniform handling
    obs_obj = env.reset()
    obs     = obs_obj.model_dump()

    log_start(task=tid, model=MODEL_NAME)

    client  = _get_llm_client()
    rewards: List[float] = []
    steps   = 0
    done    = False
    rl      = _get_rl()

    try:
        while not done:
            pid, did = _get_action(obs, client)
            action   = OPDAction(patient_id=pid, doctor_id=did)

            obs_obj, reward, done, info = env.step(action)
            obs   = obs_obj.model_dump()
            steps += 1

            # Update RL agent
            if rl and hasattr(rl, "update"):
                rl.update(reward, obs, done)

            error = info.get("error") or info.get("warning")
            log_step(
                step=steps,
                action=f"{pid}->{did}",
                reward=reward,
                done=done,
                error=error,
            )
            rewards.append(reward)

    except Exception as e:
        print(f"[DEBUG] Exception during episode: {e}", flush=True)

    finally:
        # Save RL agent
        if rl and hasattr(rl, "end_episode"):
            avg_rl = rl.end_episode()
        else:
            avg_rl = 0.0

        grade   = env.grade()
        grade["threshold"]  = task.get("reward_threshold", 0.4)
        grade["difficulty"] = diff
        score   = grade["score"]
        success = score >= grade["threshold"]

        log_end(success=success, steps=steps, score=score, rewards=rewards)

        # Q-table size
        try:
            from rl_agent import load_q_table
            qt   = load_q_table()
            size = len([k for k in qt if k != "__meta__"])
            print(f"[INFO] Q-table={size} entries | rl_avg={avg_rl:.4f} | "
                  f"served={grade['patients_served']} | score={score:.4f}", flush=True)
        except Exception:
            print(f"[INFO] score={score:.4f} served={grade['patients_served']} "
                  f"unserved={grade['patients_unserved']}", flush=True)

        _print_task_table(grade, tid, steps)

    return score, grade

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print(f"[INFO] Hospital OPD Inference | MODEL={MODEL_NAME} | "
          f"LLM={'ON' if API_BASE_URL else 'OFF — using RL/greedy agent'}", flush=True)

    all_scores: List[float]  = []
    all_grades: List[Dict]   = []
    all_ids:    List[str]    = []

    for task in TASKS:
        score, grade = run_task(task)
        all_scores.append(score)
        all_grades.append(grade)
        all_ids.append(task["task_id"])

    _print_final_table(all_grades, all_scores, all_ids)

    avg = sum(all_scores) / len(all_scores)
    print(f"[INFO] All tasks complete | Average score: {avg:.4f}", flush=True)
    return avg


if __name__ == "__main__":
    result = main()
    sys.exit(0 if result > 0 else 1)