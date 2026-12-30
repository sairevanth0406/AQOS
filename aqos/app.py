import os
from threading import Lock, Thread
from typing import Literal
from fastapi import Request
from starlette.middleware.trustedhost import TrustedHostMiddleware
from aqos import adaptive, onboarding
from aqos import devices
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field
from aqos import core
from aqos import registry
from aqos import storage
from benchmarks import experiment

app = FastAPI(title="AQOS")
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost","127.0.0.1","testserver"])
lock = Lock()
job = {"status":"idle","message":""}


class Selection(BaseModel):
    ids: list[str] = Field(min_length=1, max_length=100)


class Turn(BaseModel):
    role: Literal["user","assistant"]
    content: str = Field(min_length=1, max_length=16384)


class Chat(BaseModel):
    prompt: str = Field(min_length=1, max_length=16384)
    history: list[Turn] = Field(default_factory=list, max_length=40)
    limit: int = Field(default=256, ge=1, le=1024)


@app.get("/setup")
def setup():
    return onboarding.scan()


@app.get("/setup/job")
def progress():
    return dict(job)


def provision(rows):
    try:
        onboarding.provision(rows, lambda msg: job.update(message=msg))
        job.update(status="done", message="Ready to chat")
    except Exception as exc:
        job.update(status="error", message=str(exc))
    finally:
        lock.release()


@app.post("/setup", status_code=202)
def install(selection: Selection, request: Request):
    if request.headers.get("x-aqos-action") != "install":
        raise HTTPException(403,"Explicit setup action required")
    if not lock.acquire(blocking=False):
        raise HTTPException(409,"Another operation is running")
    try:
        rows = onboarding.plan(selection.ids)
        job.update(status="running", message="Checking selected files")
        Thread(target=provision, args=(rows,), daemon=True).start()
    except Exception as exc:
        lock.release()
        raise HTTPException(400,str(exc)) from exc
    return {"status":"accepted"}


@app.post("/chat")
def chat(query: Chat):
    if not query.prompt.strip() or len(query.history)%2 or any(
            turn.role != ("user" if i%2==0 else "assistant")
            for i,turn in enumerate(query.history)):
        raise HTTPException(422,"Enter a prompt and complete user/assistant pairs")
    if not lock.acquire(blocking=False):
        raise HTTPException(429,"Inference busy")
    try:
        ids = onboarding.preferences()
        if not ids:
            raise HTTPException(409,"Select models first")
        rows = [r for r in core.bank() if r["id"] in ids and r["ready"]]
        data = query.model_dump()
        dropped = 0
        while data["history"] and not any(
                r["context"] >= core.analyze(**data)["required"] for r in rows):
            del data["history"][:2]
            dropped += 1
        options = {"policy":adaptive.plan} if os.getenv("AQOS_POLICY_ID") else {}
        result = core.route(data, experiment.choose, run=devices.run, registry=lambda:rows, **options)
        result["omitted_pairs"] = dropped
        return JSONResponse(result,status_code=503 if "error" in result else 200)
    finally:
        lock.release()


class Query(BaseModel):
    preferred_model: str | None = Field(default=None, min_length=1, max_length=128)
    variant_id: str | None = Field(default=None, min_length=1, max_length=128)
    prompt: str = Field(min_length=1,max_length=16384)
    context: str = Field(default="",max_length=16384)
    difficulty: int = Field(default=0,ge=0,le=3)
    limit: int = Field(default=64,ge=1,le=1024)

@app.get("/")
def home():
    return FileResponse("web/index.html")

@app.get("/status")
def status():
    hw = core.hardware()
    rows = core.bank()
    core.log(core.LOCAL/"hardware.jsonl",hw)
    return dict(hardware=hw,bank=rows,budget_mb=core.budget(hw),storage=storage.snapshot(),
                unregistered_gguf=registry.unregistered(rows))

@app.post("/generate")
def generate(query: Query):
    if query.variant_id and query.preferred_model:
        raise HTTPException(422,"Choose either variant_id or preferred_model")
    if not query.prompt.strip():
        raise HTTPException(422,"Enter a prompt")
    if not lock.acquire(blocking=False):
        raise HTTPException(429,"Inference busy")
    try:
        result = core.route(query.model_dump(),experiment.choose)
        return JSONResponse(result,status_code=503 if "error" in result else 200)
    finally:
        lock.release()
