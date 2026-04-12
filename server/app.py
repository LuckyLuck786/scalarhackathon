# server/app.py
from __future__ import annotations
import logging
import os
import subprocess
import sys
import time
import threading
from typing import Any, Dict, List, Optional

import uvicorn
from fastapi import FastAPI, HTTPException, Path, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

try:
    from ..models import OPDAction, OPDObservation, OPDState
    from .opd_environment import OPDEnvironment
except ImportError:
    from models import OPDAction, OPDObservation, OPDState
    from server.opd_environment import OPDEnvironment

log = logging.getLogger("hospital-opd")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

TASKS = [
    {"task_id": "opd_easy",   "difficulty": "easy",   "reward_threshold": 0.6},
    {"task_id": "opd_medium", "difficulty": "medium",  "reward_threshold": 0.5},
    {"task_id": "opd_hard",   "difficulty": "hard",    "reward_threshold": 0.4},
]
TASK_MAP = {t["task_id"]: t["difficulty"] for t in TASKS}

app = FastAPI(
    title="Hospital OPD Scheduling — OpenEnv",
    description="""
## Hospital OPD Patient Scheduling Environment

Real-world AI environment for dynamic hospital OPD scheduling.

### How to test in Swagger UI (step by step)

**Step 1:** Run `POST /reset` → copy the `session_id` from the response body

**Step 2:** Run `POST /step` → paste the `session_id` you copied, set `patient_id` and `doctor_id`

**Step 3:** Run `GET /state?session_id=YOUR_SESSION_ID` to inspect state

**Step 4:** Run `GET /sessions` to see all active session IDs

### Task IDs
- `opd_easy` — 4 doctors, 10 patients, 5% emergency rate
- `opd_medium` — 3 doctors, 20 patients, 15% emergency rate  
- `opd_hard` — 2 doctors, 30 patients, 25% emergency rate
""",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Session store ─────────────────────────────────────────────────────────────
_lock     = threading.Lock()
_sessions: Dict[str, Dict[str, Any]] = {}
_TTL      = 1800


def _cleanup():
    now = time.time()
    with _lock:
        dead = [k for k, v in _sessions.items() if now - v["ts"] > _TTL]
        for k in dead:
            del _sessions[k]
            log.info(f"Session expired: {k}")


def _get_env(sid: str) -> OPDEnvironment:
    _cleanup()
    # Reject obviously wrong session IDs before hitting dict
    if not sid or sid in ("string", "← paste from /reset", "your-session-id-here"):
        raise HTTPException(
            status_code=404,
            detail={
                "error": "Invalid session_id placeholder.",
                "fix":   "Run POST /reset first, then copy the session_id from the response.",
                "tip":   "Run GET /sessions to see all active session IDs.",
            },
        )
    with _lock:
        s = _sessions.get(sid)
    if not s:
        with _lock:
            active = list(_sessions.keys())
        raise HTTPException(
            status_code=404,
            detail={
                "error":           f"Session '{sid}' not found.",
                "fix":             "Run POST /reset to create a session, then copy the session_id.",
                "active_sessions": active,
            },
        )
    s["ts"] = time.time()
    return s["env"]


# ── Request models ────────────────────────────────────────────────────────────

class ResetRequest(BaseModel):
    task_id: str        = Field(
        default="opd_easy",
        description="Which task to run: opd_easy | opd_medium | opd_hard",
    )
    seed: Optional[int] = Field(
        default=None,
        description="Fixed random seed for reproducibility. Leave null for random.",
    )

    model_config = {
        "json_schema_extra": {
            "example": {"task_id": "opd_easy", "seed": None}
        }
    }


class StepRequest(BaseModel):
    session_id: str = Field(
        ...,
        description="REQUIRED: Paste the session_id from POST /reset response here.",
        min_length=5,
    )
    patient_id: str = Field(
        default="NOOP",
        description="Patient ID from waiting_patients list (e.g. P001, E003) or NOOP to skip.",
    )
    doctor_id: str  = Field(
        default="NOOP",
        description="Doctor ID from doctors list (e.g. D1, D2) or NOOP to skip.",
    )

    @field_validator("session_id")
    @classmethod
    def session_id_not_placeholder(cls, v: str) -> str:
        bad = {"string", "← paste from /reset", "your-session-id",
               "opd_easy_1712345678000", "session_id_here"}
        if v.strip() in bad:
            raise ValueError(
                "session_id cannot be a placeholder. "
                "Run POST /reset first and paste the real session_id from the response."
            )
        return v.strip()

    model_config = {
        "json_schema_extra": {
            "example": {
                "session_id": "← run POST /reset and paste session_id here",
                "patient_id": "P001",
                "doctor_id":  "D1",
            }
        }
    }


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get(
    "/health",
    tags=["System"],
    summary="Health check — returns 200 when live",
)
def health():
    return {"status": "ok", "service": "hospital-opd-env", "version": "1.0.0"}


@app.get("/", tags=["System"], summary="Root info")
def root():
    return {
        "name":        "Hospital OPD Scheduling — OpenEnv",
        "version":     "1.0.0",
        "tasks":       list(TASK_MAP.keys()),
        "docs":        "/docs",
        "quick_start": "POST /reset → copy session_id → POST /step",
    }


@app.get("/tasks", tags=["Environment"], summary="List all tasks")
def list_tasks():
    return {"tasks": TASKS}


@app.get(
    "/sessions",
    tags=["System"],
    summary="List active session IDs — copy one to use in /step",
)
def list_sessions():
    _cleanup()
    with _lock:
        sessions = list(_sessions.keys())
    return {
        "sessions": sessions,
        "count":    len(sessions),
        "tip":      "Copy a session_id from here and paste it into POST /step",
    }


@app.delete(
    "/sessions/{session_id}",
    tags=["System"],
    summary="Delete a session by ID",
)
def delete_session(
    session_id: str = Path(
        ...,
        description="session_id to delete",
        example="opd_easy_1712345678123",
        min_length=5,
    )
):
    """Delete a specific session. Get valid session_id from GET /sessions."""
    with _lock:
        if session_id not in _sessions:
            active = list(_sessions.keys())
            raise HTTPException(
                status_code=404,
                detail={
                    "error":           f"Session '{session_id}' not found.",
                    "active_sessions": active,
                    "tip":             "Run GET /sessions to see valid session IDs.",
                },
            )
        del _sessions[session_id]
    return {"deleted": session_id, "status": "ok"}


@app.post(
    "/reset",
    tags=["Environment"],
    summary="Reset — start new episode, get session_id",
)
def reset(req: ResetRequest):
    """
    Start a new episode.

    **Returns** a `session_id` — copy it and use it in POST /step.
    """
    if req.task_id not in TASK_MAP:
        raise HTTPException(
            status_code=422,
            detail={
                "error": f"Unknown task_id '{req.task_id}'",
                "valid": list(TASK_MAP.keys()),
            },
        )
    env = OPDEnvironment(task_difficulty=TASK_MAP[req.task_id])
    obs = env.reset(seed=req.seed)
    sid = f"{req.task_id}_{int(time.time() * 1000)}"

    with _lock:
        _sessions[sid] = {"env": env, "ts": time.time()}

    log.info(f"Reset | session={sid} task={req.task_id} seed={env._seed}")

    return {
        "session_id":       sid,
        "observation":      obs.model_dump(),
        "info":             {"task": req.task_id, "seed": env._seed},
        "NEXT_STEP":        f"Copy session_id='{sid}' → paste into POST /step",
        "active_patients":  [p["patient_id"] for p in obs.waiting_patients[:3]],
        "available_doctors": [d["doctor_id"] for d in obs.doctors if d.get("is_free")],
    }


@app.post(
    "/step",
    tags=["Environment"],
    summary="Step — assign patient to doctor (paste session_id from /reset)",
)
def step(req: StepRequest):
    """
    Take one scheduling step.

    **Before using this:**
    1. Run `POST /reset` to get a `session_id`
    2. Run `GET /sessions` to confirm it's active
    3. Paste the `session_id` here

    Use `NOOP` for `patient_id` and `doctor_id` to advance time without assigning.
    """
    env    = _get_env(req.session_id)
    action = OPDAction(patient_id=req.patient_id, doctor_id=req.doctor_id)

    obs, reward, done, info = env.step(action)

    result: Dict[str, Any] = {
        "observation": obs.model_dump(),
        "reward":      reward,
        "done":        done,
        "info":        info,
    }

    if done:
        grade           = env.grade()
        result["grade"] = grade
        with _lock:
            _sessions.pop(req.session_id, None)
        log.info(f"Done | session={req.session_id} score={grade['score']:.4f}")

    return result


@app.get(
    "/state",
    tags=["Environment"],
    summary="State — full environment state (run GET /sessions first for valid IDs)",
)
def state(
    session_id: str = Query(
        ...,
        description="Paste session_id from POST /reset or from GET /sessions",
        example="opd_easy_1712345678000",
    )
):
    """Returns full environment state. Run GET /sessions first to find a valid session_id."""
    return _get_env(session_id).state.model_dump()


@app.get(
    "/demo",
    tags=["System"],
    summary="Auto demo — runs 5 steps automatically, no session needed",
)
def demo():
    """One-click demo — no session_id needed. Verifies the whole flow works."""
    env = OPDEnvironment(task_difficulty="easy")
    obs = env.reset(seed=42)
    results = []
    for _ in range(5):
        wp  = obs.waiting_patients
        drs = [d for d in obs.doctors if d.get("is_free")]
        pid = wp[0]["patient_id"]  if (wp and drs) else "NOOP"
        did = drs[0]["doctor_id"]  if (wp and drs) else "NOOP"
        obs, reward, done, info = env.step(OPDAction(patient_id=pid, doctor_id=did))
        results.append({"action": f"{pid}->{did}", "reward": reward, "done": done})
        if done:
            break
    return {
        "status":       "ok",
        "steps_run":    len(results),
        "results":      results,
        "queue_length": obs.queue_length,
        "message":      "Demo passed — full flow working correctly",
    }


@app.post(
    "/run_inference",
    tags=["Evaluation"],
    summary="Run inference.py — returns [START]/[STEP]/[END] stdout",
)
def run_inference():
    """
    Triggers `inference.py` as subprocess.
    Returns structured output with `[START]`, `[STEP]`, `[END]` lines
    in the exact format required by hackathon judges.
    """
    try:
        result = subprocess.run(
            [sys.executable, "inference.py"],
            capture_output=True,
            text=True,
            timeout=1200,
            env=os.environ.copy(),
        )
        raw   = result.stdout
        lines = [l for l in raw.split("\n") if l.strip()]

        start_lines = [l for l in lines if l.startswith("[START]")]
        step_lines  = [l for l in lines if l.startswith("[STEP]")]
        end_lines   = [l for l in lines if l.startswith("[END]")]
        info_lines  = [l for l in lines if l.startswith("[INFO]")]

        return {
            "returncode":   result.returncode,
            "format_ok":    len(start_lines) > 0 and len(end_lines) > 0,
            "summary": {
                "tasks_run":  len(start_lines),
                "total_steps": len(step_lines),
                "ended_cleanly": len(end_lines),
            },
            "start_lines":  start_lines,
            "end_lines":    end_lines,
            "info_lines":   info_lines,
            "stdout_lines": lines,
            "raw_stdout":   raw[-8000:],
            "stderr":       result.stderr[-1000:] if result.stderr else "",
        }
    except subprocess.TimeoutExpired:
        raise HTTPException(408, "Inference timed out (>20 min)")
    except Exception as e:
        log.error(f"run_inference failed: {e}")
        raise HTTPException(500, str(e))


def main():
    port = int(os.environ.get("PORT", 7860))
    log.info(f"Starting on port {port}")
    uvicorn.run(
        "server.app:app",
        host="0.0.0.0",
        port=port,
        log_level="info",
        reload=False,
    )


if __name__ == "__main__":
    main()