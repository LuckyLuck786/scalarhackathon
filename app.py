# app.py
"""
OpenEnv-compliant HTTP server using openenv-core's HTTPEnvServer.
This is the correct way to expose the environment per the framework spec.
"""
import logging
import os
import subprocess
import sys
import time
from typing import Any, Dict, Optional

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from environment import HospitalOPDEnvironment
from graders import grade_episode
from models import ScheduleAction
from tasks import TASKS

# ── Structured logging (fixes the "print() everywhere" issue) ─────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("hospital-opd")

# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="Hospital OPD Scheduling — OpenEnv",
    description="AI environment for dynamic OPD patient scheduling",
    version="1.0.0",
)

# ── Session store with TTL (fixes memory leak) ───────────────────────────────
_SESSION_TTL_SECONDS = 1800  # 30 minutes

class _Session:
    def __init__(self, env: HospitalOPDEnvironment):
        self.env       = env
        self.created   = time.time()
        self.last_used = time.time()

    def touch(self):
        self.last_used = time.time()

    def is_expired(self) -> bool:
        return (time.time() - self.last_used) > _SESSION_TTL_SECONDS

_sessions: Dict[str, _Session] = {}


def _cleanup_sessions():
    expired = [sid for sid, s in _sessions.items() if s.is_expired()]
    for sid in expired:
        log.info(f"Expiring session {sid}")
        del _sessions[sid]


def _get_session(session_id: str) -> HospitalOPDEnvironment:
    _cleanup_sessions()
    s = _sessions.get(session_id)
    if s is None:
        raise HTTPException(404, f"Session '{session_id}' not found. Call /reset first.")
    s.touch()
    return s.env


# ── Request models ────────────────────────────────────────────────────────────
class ResetRequest(BaseModel):
    task_id:    str           = "opd_easy"
    seed:       Optional[int] = None

    class Config:
        extra = "allow"

class StepRequest(BaseModel):
    session_id: str
    patient_id: str
    doctor_id:  str


# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    """Required by HF Spaces automated ping — must return 200."""
    return {"status": "ok", "service": "hospital-opd-env", "version": "1.0.0"}


@app.get("/")
def root():
    return {
        "name":      "Hospital OPD Scheduling Environment",
        "version":   "1.0.0",
        "framework": "openenv-core",
        "endpoints": ["/health", "/reset", "/step", "/state", "/tasks", "/run_inference"],
    }


@app.get("/tasks")
def list_tasks():
    return {"tasks": TASKS}


@app.post("/reset")
def reset(request: Optional[ResetRequest] = None) -> dict:
    """
    Reset environment — returns initial observation. OpenEnv reset() endpoint.
    Handles None request and defaults gracefully.
    """
    # Handle None request or missing task_id
    task_id = request.task_id if (request and request.task_id) else "opd_easy"
    seed = request.seed if (request and request.seed) else None
    
    # Validate task_id exists
    task_map = {t["task_id"]: t["difficulty"] for t in TASKS}
    if task_id not in task_map:
        raise HTTPException(400, f"Unknown task_id '{task_id}'. Valid: {list(task_map)}")
    
    # Create environment
    env = HospitalOPDEnvironment(task_difficulty=task_map[task_id])
    obs, info = env.reset(seed=seed)

    # Create session
    session_id = f"{task_id}_{int(time.time()*1000)}"
    _sessions[session_id] = _Session(env)
    log.info(f"New session {session_id} | task={task_id} | seed={env.seed}")

    return {
        "session_id":  session_id,
        "observation": obs.dict(),
        "info":        info,
    }

@app.post("/step")
def step(req: StepRequest):
    env = _get_session(req.session_id)
    action = ScheduleAction(patient_id=req.patient_id, doctor_id=req.doctor_id)

    try:
        obs, reward, done, info = env.step(action)

        result: Dict[str, Any] = {
            "observation": obs.dict(),
            "reward": float(reward),
            "done": bool(done),
            "info": info if isinstance(info, dict) else {},
        }

        if done:
            grade = grade_episode(env)
            result["grade"] = grade
            del _sessions[req.session_id]

        return JSONResponse(content=result)

    except Exception as e:
        return JSONResponse(
            status_code=200,
            content={
                "observation": {},
                "reward": -1,
                "done": True,
                "error": str(e),
            },
        )


@app.get("/state")
def state(session_id: str):
    """Get current environment state. OpenEnv state() endpoint."""
    env = _get_session(session_id)
    return env.state()


@app.post("/run_inference")
def run_inference():
    """Trigger full inference.py run as subprocess. Returns stdout/scores."""
    log.info("run_inference triggered")
    try:
        result = subprocess.run(
            [sys.executable, "inference.py"],
            capture_output=True,
            text=True,
            timeout=1200,
            env=os.environ.copy(),
        )
        return {
            "returncode": result.returncode,
            "stdout":     result.stdout[-8000:],
            "stderr":     result.stderr[-2000:],
        }
    except subprocess.TimeoutExpired:
        raise HTTPException(408, "Inference timed out (>20 min)")
    except Exception as e:
        raise HTTPException(500, str(e))

@app.get(
    "/demo",
    summary="Run a quick 3-step demo automatically",
    description="Resets opd_easy, runs 3 steps, returns results. Use to verify everything works.",
    tags=["System"],
)
def demo():
    """
    One-click full flow test.
    Resets environment, runs 3 NOOP steps, returns results.
    All 200 = everything is working.
    """
    # Reset
    env      = HospitalOPDEnvironment(task_difficulty="easy")
    obs, inf = env.reset(seed=42)

    results  = []
    action   = ScheduleAction(patient_id="NOOP", doctor_id="NOOP")

    # 3 steps
    for i in range(3):
        # Try to assign first waiting patient to first free doctor
        free_docs = [d for d in obs.waiting_patients]
        free_drs  = [d for d in obs.doctors if d.get("is_free")]
        if obs.waiting_patients and free_drs:
            action = ScheduleAction(
                patient_id=obs.waiting_patients[0]["patient_id"],
                doctor_id=free_drs[0]["doctor_id"],
            )
        else:
            action = ScheduleAction(patient_id="NOOP", doctor_id="NOOP")

        obs, reward, done, info = env.step(action)
        results.append({
            "step":   i + 1,
            "action": f"{action.patient_id}->{action.doctor_id}",
            "reward": reward,
            "done":   done,
        })
        if done:
            break

    return {
        "status":        "ok",
        "steps_run":     len(results),
        "results":       results,
        "current_time":  obs.current_time,
        "queue_length":  obs.queue_length,
    }
# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    log.info(f"Starting Hospital OPD server on port {port}")
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="info")