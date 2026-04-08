"""
server.py
---------
Lightweight FastAPI wrapper that exposes EmailTriageEnv as an HTTP API.
Required for Hugging Face Spaces deployment.

Endpoints:
    GET  /health         – liveness probe
    GET  /               – environment metadata
    POST /reset          – start a new episode
    POST /step           – take one action
    GET  /state          – inspect current state
    POST /grade          – get final score for current episode
"""

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from env import EmailTriageEnv, EmailAction
from graders import grade

app = FastAPI(
    title="Email Triage OpenEnv",
    description="A realistic email-triage environment for agent evaluation.",
    version="1.0.0",
)

# One global environment instance per server process.
# For multi-user/parallel evaluation, spin up separate containers.
_env: EmailTriageEnv | None = None


# ── Request / response schemas ────────────────────────────────────────────────

class ResetRequest(BaseModel):
    task_id: str = "easy"


class StepRequest(BaseModel):
    action_type: str
    email_id: str
    label: str | None = None
    reply_text: str | None = None


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/")
def root():
    return {
        "name": "email-triage-env",
        "version": "1.0.0",
        "tasks": ["easy", "medium", "hard"],
        "docs": "/docs",
    }


@app.post("/reset")
def reset(req: ResetRequest):
    global _env
    if req.task_id not in ("easy", "medium", "hard"):
        raise HTTPException(status_code=400, detail="task_id must be easy, medium, or hard")
    _env = EmailTriageEnv(task_id=req.task_id)
    obs = _env.reset()
    return obs.dict()


@app.post("/step")
def step(req: StepRequest):
    if _env is None:
        raise HTTPException(status_code=400, detail="Call /reset first to start an episode")
    action = EmailAction(
        action_type=req.action_type,
        email_id=req.email_id,
        label=req.label,
        reply_text=req.reply_text,
    )
    obs, reward, done, info = _env.step(action)
    return {
        "observation": obs.dict(),
        "reward": reward.dict(),
        "done": done,
        "info": info,
    }


@app.get("/state")
def state():
    if _env is None:
        raise HTTPException(status_code=400, detail="No active episode – call /reset first")
    return _env.state()


@app.post("/grade")
def grade_episode():
    if _env is None:
        raise HTTPException(status_code=400, detail="No active episode – call /reset first")
    s = grade(_env.task_id, _env.state())
    return {"task_id": _env.task_id, "score": s}


# ── Launch ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run("server:app", host="0.0.0.0", port=7860, reload=False)
