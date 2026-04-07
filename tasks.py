# tasks.py
TASKS = [
    {
        "task_id": "opd_easy",
        "name": "OPD Scheduling - Easy",
        "difficulty": "easy",
        "description": "Schedule 10 patients across 4 doctors with low emergency rate. Minimize average wait time.",
        "max_steps": 50,
        "reward_threshold": 0.6
    },
    {
        "task_id": "opd_medium",
        "name": "OPD Scheduling - Medium",
        "difficulty": "medium",
        "description": "Schedule 20 patients across 3 doctors with 15% emergency walk-in rate.",
        "max_steps": 100,
        "reward_threshold": 0.5
    },
    {
        "task_id": "opd_hard",
        "name": "OPD Scheduling - Hard",
        "difficulty": "hard",
        "description": "Schedule 30 patients across 2 overloaded doctors with 25% emergency rate. Strict critical patient SLAs.",
        "max_steps": 150,
        "reward_threshold": 0.4
    }
]

def get_task(task_id: str):
    for t in TASKS:
        if t["task_id"] == task_id:
            return t
    raise ValueError(f"Unknown task_id: {task_id}")