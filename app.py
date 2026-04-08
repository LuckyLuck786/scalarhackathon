# app.py
"""
FastAPI server exposing the OpenEnv HTTP API.
This keeps the Docker container alive and allows:
  GET  /health         → 200 OK (required by HF Spaces ping check)
  POST /reset          → reset environment
  POST /step           → take one step
  GET  /state          → get current state
  GET  /tasks          → list available tasks
  POST /run_inference  → trigger full inference run (returns scores)
"""

import os
import sys
import subprocess
from typing import Dict, Any, Optional

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from environment import HospitalOPDEnvironment
from models import ScheduleAction, OPDObservation
from graders import grade_episode
from tasks import TASKS

app = FastAPI(
    title="Hospital OPD Scheduling — OpenEnv",
    description="AI environment for dynamic OPD patient scheduling",
    version="1.0.0",
)

# Global environment instances per session
_envs: Dict[str, HospitalOPDEnvironment] = {}


# ── Request/Response models ──────────────────────────────────────────────────

class ResetRequest(BaseModel):
    task_id: str = "opd_easy"
    seed: Optional[int] = None


class StepRequest(BaseModel):
    session_id: str
    patient_id: str
    doctor_id: str


# ── Routes ───────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    """Required by HF Spaces — must return 200."""
    return {"status": "ok", "service": "hospital-opd-env"}


@app.get("/")
def root():
    return {
        "name": "Hospital OPD Scheduling Environment",
        "version": "1.0.0",
        "endpoints": ["/health", "/reset", "/step", "/state", "/tasks", "/run_inference"],
    }


@app.get("/tasks")
def list_tasks():
    return {"tasks": TASKS}


@app.post("/reset")
def reset(req: ResetRequest):
    """Reset environment for a task. Returns initial observation."""
    task_map = {t["task_id"]: t["difficulty"] for t in TASKS}
    if req.task_id not in task_map:
        raise HTTPException(status_code=400, detail=f"Unknown task_id: {req.task_id}")

    difficulty = task_map[req.task_id]
    env = HospitalOPDEnvironment(task_difficulty=difficulty)
    obs, info = env.reset(seed=req.seed)

    session_id = f"{req.task_id}_{id(env)}"
    _envs[session_id] = env

    return {
        "session_id": session_id,
        "observation": obs.dict(),
        "info": info,
    }


@app.post("/step")
def step(req: StepRequest):
    """Take one step in the environment."""
    env = _envs.get(req.session_id)
    if env is None:
        raise HTTPException(status_code=404, detail=f"Session {req.session_id} not found. Call /reset first.")

    action = ScheduleAction(patient_id=req.patient_id, doctor_id=req.doctor_id)
    obs, reward, done, info = env.step(action)

    result = {
        "observation": obs.dict(),
        "reward": reward,
        "done": done,
        "info": info,
    }

    if done:
        grade = grade_episode(env)
        result["grade"] = grade
        del _envs[req.session_id]

    return result


@app.get("/state")
def state(session_id: str):
    """Get current state of an environment session."""
    env = _envs.get(session_id)
    if env is None:
        raise HTTPException(status_code=404, detail=f"Session {session_id} not found.")
    return env.state()


@app.post("/run_inference")
def run_inference():
    """
    Trigger the full inference script as a subprocess.
    Returns scores for all tasks.
    """
    try:
        result = subprocess.run(
            [sys.executable, "inference.py"],
            capture_output=True,
            text=True,
            timeout=1200,  # 20 min max
            env=os.environ.copy(),
        )
        return {
            "returncode": result.returncode,
            "stdout": result.stdout[-5000:],  # last 5000 chars
            "stderr": result.stderr[-2000:],
        }
    except subprocess.TimeoutExpired:
        raise HTTPException(status_code=408, detail="Inference timed out (>20 min)")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    print(f"[INFO] Starting FastAPI server on port {port}", flush=True)
    uvicorn.run(app, host="0.0.0.0", port=port)