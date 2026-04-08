# inference.py
"""
Inference script for Hospital OPD Scheduling Environment.

STDOUT FORMAT (exact match required by hackathon):
  [START] task=<task_id> env=hospital-opd model=<model_name>
  [STEP]  step=<n> action=<patient_id>-><doctor_id> reward=<0.00> done=<true|false> error=<msg|null>
  [END]   success=<true|false> steps=<n> score=<0.000> rewards=<r1,r2,...>
"""

import os
import sys
from typing import List, Optional, Dict

from environment import HospitalOPDEnvironment
from agent import get_action, update_rl, end_episode
from graders import grade_episode
from tasks import TASKS
from models import ScheduleAction

MODEL_NAME   = os.environ.get("MODEL_NAME",   "gpt-4o-mini")
API_BASE_URL = os.environ.get("API_BASE_URL", "").strip()
BENCHMARK    = "hospital-opd"

# ── Hackathon-required log helpers ───────────────────────────────────────────

def log_start(task: str, env: str, model: str):
    print(f"[START] task={task} env={env} model={model}", flush=True)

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

# ── ASCII table helpers ───────────────────────────────────────────────────────

def _bar(value: float, width: int = 20, fill: str = "█", empty: str = "░") -> str:
    filled = round(value * width)
    return fill * filled + empty * (width - filled)

def _rating(score: float) -> str:
    if score >= 0.90: return "EXCELLENT"
    if score >= 0.75: return "GOOD     "
    if score >= 0.55: return "FAIR     "
    return              "POOR     "

def _compliance_label(v: float) -> str:
    if v >= 0.90: return "PASS"
    if v >= 0.60: return "WARN"
    return               "FAIL"

def print_task_summary(grade: Dict, task_id: str, steps: int):
    """Print a detailed ASCII summary table for one task."""
    w = 62
    line = "─" * w

    score     = grade["score"]
    diff      = grade.get("difficulty", "?")
    served    = grade["patients_served"]
    unserved  = grade["patients_unserved"]
    total     = served + unserved
    avg_wait  = grade["avg_wait_minutes"]
    crit_comp = grade["critical_compliance"]
    balance   = grade["load_balance_score"]
    s_urg     = grade["served_by_urgency"]
    u_urg     = grade["unserved_by_urgency"]
    docs      = grade.get("doctor_stats", [])

    print(f"\n┌{line}┐")
    print(f"│{'  TASK REPORT: ' + task_id.upper():^{w}}│")
    print(f"│{'  Difficulty: ' + diff.upper() + '  |  Steps: ' + str(steps):^{w}}│")
    print(f"├{line}┤")

    # Overall score
    print(f"│  {'Overall Score':<20} {_bar(score):<22} {score*100:5.1f}%  │")
    print(f"│  {'Rating':<20} {_rating(score):<30}│")
    print(f"├{line}┤")

    # Core metrics
    print(f"│  {'METRIC':<22} {'BAR':<22} {'VALUE':>8}  │")
    print(f"│  {'─'*22:<22} {'─'*22:<22} {'─'*8:>8}  │")

    tp = grade["throughput"]
    ws = grade["wait_score"]
    print(f"│  {'Throughput':<22} {_bar(tp):<22} {tp*100:7.1f}%  │")
    print(f"│  {'Wait Score':<22} {_bar(ws):<22} {ws*100:7.1f}%  │")
    print(f"│  {'Critical Compliance':<22} {_bar(crit_comp):<22} {crit_comp*100:7.1f}%  │")
    print(f"│  {'Load Balance':<22} {_bar(balance):<22} {balance*100:7.1f}%  │")
    print(f"│  {'Avg Wait Time':<22} {'':22} {avg_wait:6.1f}min  │")
    print(f"├{line}┤")

    # Patient triage breakdown
    print(f"│  {'TRIAGE BREAKDOWN':<{w-2}}│")
    print(f"│  {'─'*58:<{w-2}}│")
    print(f"│  {'Urgency':<12} {'Served':>8} {'Unserved':>10} {'Total':>7} {'Served%':>9}  │")
    print(f"│  {'─'*12:<12} {'─'*8:>8} {'─'*10:>10} {'─'*7:>7} {'─'*9:>9}  │")

    for urgency in ["critical", "high", "medium", "low"]:
        s  = s_urg.get(urgency, 0)
        u  = u_urg.get(urgency, 0)
        t  = s + u
        pct = (s / t * 100) if t > 0 else 0.0
        tag = ""
        if urgency == "critical":
            tag = " " + _compliance_label(crit_comp)
        print(f"│  {urgency.upper():<12} {s:>8} {u:>10} {t:>7} {pct:>8.0f}%{tag:<5} │")

    print(f"│  {'─'*58:<{w-2}}│")
    print(f"│  {'TOTAL':<12} {served:>8} {unserved:>10} {total:>7} {served/max(total,1)*100:>8.0f}%       │")
    print(f"├{line}┤")

    # Doctor workload
    if docs:
        print(f"│  {'DOCTOR WORKLOAD':<{w-2}}│")
        print(f"│  {'─'*58:<{w-2}}│")
        max_seen = max(d["patients_seen"] for d in docs) if docs else 1
        for d in docs:
            bar_w = int((d["patients_seen"] / max(max_seen, 1)) * 18)
            bar   = "█" * bar_w + "░" * (18 - bar_w)
            print(f"│  {d['id']:<5} {d['name']:<15} {bar} {d['patients_seen']:>3} pts  │")

    print(f"└{line}┘")


def print_final_summary(all_grades: List[Dict], all_scores: List[float], task_ids: List[str]):
    """Print the final cross-task summary table."""
    w = 62
    line = "─" * w
    avg  = sum(all_scores) / len(all_scores)

    print(f"\n╔{'═'*w}╗")
    print(f"║{'  HOSPITAL OPD SCHEDULING — FINAL REPORT':^{w}}║")
    print(f"║{'  ' + str(len(TASKS)) + ' tasks completed  |  Model: ' + MODEL_NAME:^{w}}║")
    print(f"╠{'═'*w}╣")
    print(f"║  {'TASK':<16} {'SCORE':>7} {'SERVED':>7} {'WAIT':>7} {'CRIT%':>7} {'STATUS':>9}  ║")
    print(f"║  {'─'*16:<16} {'─'*7:>7} {'─'*7:>7} {'─'*7:>7} {'─'*7:>7} {'─'*9:>9}  ║")

    for i, (grade, score, tid) in enumerate(zip(all_grades, all_scores, task_ids)):
        status = "PASS" if score >= grade.get("threshold", 0.4) else "FAIL"
        crit   = grade["critical_compliance"] * 100
        wait   = grade["avg_wait_minutes"]
        srv    = grade["patients_served"]
        print(
            f"║  {tid:<16} {score:>6.3f} {srv:>7} {wait:>6.1f}m "
            f"{crit:>6.0f}%  {'  '+status:>9}  ║"
        )

    print(f"╠{'═'*w}╣")
    print(f"║  {'Average Score':<16} {avg:>6.3f}{'':>38}║")
    print(f"║  {'Q-table entries':<16} ", end="")

    try:
        from rl_agent import load_q_table
        qt   = load_q_table()
        size = len([k for k in qt if not k.startswith('"__') and k != "__meta__"])
        print(f"{size:>6} learned state-action pairs{'':>15}║")
    except Exception:
        print(f"{'N/A':>6}{'':>34}║")

    # Overall rating bar
    print(f"║  {'Overall Rating':<16} {_bar(avg, 30):<32}║")
    print(f"╠{'═'*w}╣")

    # Improvement tips
    print(f"║  {'WHAT NEEDS IMPROVEMENT':^{w}}║")
    print(f"║  {'─'*58:<{w-2}}║")

    for grade, tid in zip(all_grades, task_ids):
        issues = []
        if grade["critical_compliance"] < 0.8:
            issues.append("critical wait time violations")
        if grade["avg_wait_minutes"] > 20:
            issues.append(f"high avg wait ({grade['avg_wait_minutes']:.0f}min)")
        if grade["patients_unserved"] > 5:
            issues.append(f"{grade['patients_unserved']} patients unserved")
        if issues:
            issue_str = ", ".join(issues)
            print(f"║  {tid:<14}: {issue_str[:44]:<44}  ║")
        else:
            print(f"║  {tid:<14}: all metrics passing                              ║")

    print(f"╚{'═'*w}╝\n")


# ── Single task runner ────────────────────────────────────────────────────────

def run_task(task: dict) -> float:
    difficulty = task["difficulty"]
    task_id    = task["task_id"]

    env      = HospitalOPDEnvironment(task_difficulty=difficulty)
    obs, inf = env.reset()

    log_start(task=task_id, env=BENCHMARK, model=MODEL_NAME)

    rewards: List[float] = []
    steps_taken = 0
    done        = False

    try:
        while not done:
            action, source = get_action(obs)
            action_str     = f"{action.patient_id}->{action.doctor_id}"

            obs_next, reward, done, step_info = env.step(action)
            steps_taken += 1

            update_rl(reward, obs_next, done)

            error_msg = step_info.get("error") or step_info.get("warning")
            log_step(step=steps_taken, action=action_str,
                     reward=reward, done=done, error=error_msg)

            rewards.append(reward)
            obs = obs_next

    except Exception as exc:
        print(f"[DEBUG] Exception: {exc}", flush=True)
    finally:
        avg_ep_reward = end_episode()

        grade         = grade_episode(env)
        grade["threshold"] = task.get("reward_threshold", 0.4)
        score         = grade["score"]
        success       = score >= task.get("reward_threshold", 0.4)

        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)

        # Q-table size line
        try:
            from rl_agent import load_q_table
            qt   = load_q_table()
            size = len([k for k in qt if not k.startswith('"__') and k != "__meta__"])
            print(f"[INFO] Q-table has {size} learned state-action pairs", flush=True)
        except Exception:
            pass

        print(
            f"[INFO] task={task_id} score={score:.4f} "
            f"served={grade['patients_served']} unserved={grade['patients_unserved']} "
            f"avg_wait={grade['avg_wait_minutes']}min "
            f"critical_compliance={grade['critical_compliance']} "
            f"rl_avg_reward={avg_ep_reward:.4f}",
            flush=True,
        )

        # ASCII per-task table
        print_task_summary(grade, task_id, steps_taken)

    return score, grade


# ── Main ──────────────────────────────────────────────────────────────────────

from tasks import TASKS  # needed for final summary

def main():
    print(f"[INFO] Hospital OPD Scheduling — Inference Script", flush=True)
    print(
        f"[INFO] MODEL={MODEL_NAME} | "
        f"API_BASE={'SET' if API_BASE_URL else 'NOT SET — using RL agent'}",
        flush=True,
    )

    all_scores = []
    all_grades = []
    all_ids    = []

    for task in TASKS:
        score, grade = run_task(task)
        all_scores.append(score)
        all_grades.append(grade)
        all_ids.append(task["task_id"])

    print_final_summary(all_grades, all_scores, all_ids)
    return sum(all_scores) / len(all_scores)


if __name__ == "__main__":
    result = main()
    sys.exit(0 if result > 0 else 1)