# graders.py
from typing import Dict, Any
from environment import HospitalOPDEnvironment
from models import Urgency


def grade_episode(env: HospitalOPDEnvironment) -> Dict[str, Any]:
    """Grade a completed episode. Returns score in 0.0-1.0 range."""
    served = env.served_patients
    waiting = env.waiting_patients

    if not served:
        return {
            "score": 0.0, "reward": 0.0,
            "throughput": 0.0, "avg_wait_minutes": 0.0,
            "wait_score": 0.0, "critical_compliance": 0.0,
            "load_balance_score": 0.0, "patients_served": 0,
            "patients_unserved": len(waiting),
            "total_env_reward": 0.0,
        }

    total_patients = len(served) + len(waiting)

    # Metric 1: Throughput
    throughput = len(served) / max(total_patients, 1)

    # Metric 2: Average wait time score
    avg_wait = sum(p.wait_time for p in served) / len(served)
    wait_score = max(0.0, 1.0 - avg_wait / 60.0)

    # Metric 3: Critical patient compliance (seen within 5 min)
    critical_served = [p for p in served if p.urgency == Urgency.CRITICAL]
    if not critical_served:
        critical_score = 1.0
    else:
        critical_ok = sum(1 for p in critical_served if p.wait_time <= 5.0)
        critical_score = critical_ok / len(critical_served)

    # Metric 4: Load balancing
    patients_per_doc = [d.patients_seen for d in env.doctors]
    if len(patients_per_doc) > 1:
        mean = sum(patients_per_doc) / len(patients_per_doc)
        std_dev = (sum((x - mean) ** 2 for x in patients_per_doc) / len(patients_per_doc)) ** 0.5
        balance_score = max(0.0, 1.0 - std_dev / 10.0)
    else:
        balance_score = 1.0

    final_score = (
        0.30 * throughput
        + 0.30 * wait_score
        + 0.25 * critical_score
        + 0.15 * balance_score
    )
    final_score = round(min(1.0, max(0.0, final_score)), 4)

    return {
        "score": final_score,
        "reward": final_score,
        "throughput": round(throughput, 4),
        "avg_wait_minutes": round(avg_wait, 2),
        "wait_score": round(wait_score, 4),
        "critical_compliance": round(critical_score, 4),
        "load_balance_score": round(balance_score, 4),
        "patients_served": len(served),
        "patients_unserved": len(waiting),
        "total_env_reward": round(env.total_reward, 4),
    }