"""REST API. Run: uvicorn api:app --port 8000"""
import logging
import os
import secrets
import time
from collections import defaultdict, deque
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, Field

import query

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("legal-api")
app = FastAPI(title="Legal Assistant API")

RATE_LIMIT = 20  # requests per minute per client IP (in memory, single process)
_hits: dict[str, deque] = defaultdict(deque)


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=8000)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    history: list[Message] = Field(default_factory=list, max_length=20)


def guard(request: Request, x_api_key: str = Header(default="")):
    expected = os.getenv("API_KEY")
    if expected and not secrets.compare_digest(x_api_key.encode(), expected.encode()):
        raise HTTPException(401, "Invalid API key")
    now, hits = time.monotonic(), _hits[request.client.host]
    while hits and now - hits[0] > 60:
        hits.popleft()
    if len(hits) >= RATE_LIMIT:
        raise HTTPException(429, "Too many requests")
    hits.append(now)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat", dependencies=[Depends(guard)])
def chat(req: ChatRequest):
    start = time.perf_counter()
    try:
        result = query.answer(req.question, [m.model_dump() for m in req.history])
    except Exception:
        log.exception("chat failed")
        raise HTTPException(502, "Could not generate an answer. Please try again.")
    log.info("chat latency=%.2fs sources=%s", time.perf_counter() - start,
             [s["source"] for s in result["sources"]])
    return result

from fastapi.staticfiles import StaticFiles

app.mount("/", StaticFiles(directory="static", html=True), name="static")
