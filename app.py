from threading import Lock
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field
import core
import registry
import storage
import experiment

app = FastAPI(title="AQOS")
lock = Lock()

class Query(BaseModel):
    preferred_model: str | None = Field(default=None, min_length=1, max_length=128)
    variant_id: str | None = Field(default=None, min_length=1, max_length=128)
    prompt: str = Field(min_length=1,max_length=16384)
    context: str = Field(default="",max_length=16384)
    difficulty: int = Field(default=0,ge=0,le=3)
    limit: int = Field(default=64,ge=1,le=1024)

@app.get("/")
def home():
    return FileResponse("index.html")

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
