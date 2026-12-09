"""FastAPI app: /api/ask streams a grounded answer over Server-Sent Events."""
from __future__ import annotations

import json
import logging
import os
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .llm import llm_enabled, model_name, stream_answer
from .rag import RagIndex

DOCS_DIR = Path(os.getenv("DOCS_DIR", "data/docs"))
STATIC_DIR = Path(__file__).parent / "static"
RATE_LIMIT = int(os.getenv("RATE_LIMIT_PER_MIN", "8"))
# Hard cap on total requests per minute across all clients, so spoofed or
# distributed traffic cannot run up the API bill.
GLOBAL_LIMIT = int(os.getenv("GLOBAL_LIMIT_PER_MIN", "60"))
MAX_TRACKED_CLIENTS = 5000

log = logging.getLogger("docmind")
state: dict[str, RagIndex] = {}
_hits: dict[str, deque] = defaultdict(deque)
_global_hits: deque = deque()


@asynccontextmanager
async def lifespan(app: FastAPI):
    index = RagIndex()
    if not index.load():
        index.build(DOCS_DIR)
        index.save()
    state["index"] = index
    yield


app = FastAPI(title="DocMind RAG", version="1.0.0", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=500)
    top_k: int = Field(4, ge=1, le=8)


def client_ip(request: Request) -> str:
    """Best-effort client address.

    Behind a reverse proxy (Render) the proxy appends the real client address to
    the END of X-Forwarded-For. Earlier entries can be forged by the caller, so
    only the last entry is trusted.
    """
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[-1].strip()[:64]
    return request.client.host if request.client else "unknown"


def _prune(window: deque, now: float) -> None:
    while window and now - window[0] > 60:
        window.popleft()


def check_rate_limit(ip: str) -> None:
    now = time.time()

    _prune(_global_hits, now)
    if len(_global_hits) >= GLOBAL_LIMIT:
        raise HTTPException(429, "The demo is busy right now. Please try again shortly.")

    # Keep memory bounded: drop idle clients when the table grows large.
    if len(_hits) > MAX_TRACKED_CLIENTS:
        for key in [k for k, w in _hits.items() if not w or now - w[-1] > 60]:
            del _hits[key]

    window = _hits[ip]
    _prune(window, now)
    if len(window) >= RATE_LIMIT:
        raise HTTPException(429, "Rate limit reached. Please wait a minute.")
    window.append(now)
    _global_hits.append(now)


def sse(payload: dict) -> str:
    return f"data: {json.dumps(payload)}\n\n"


@app.get("/api/health")
def health():
    index = state.get("index")
    return {
        "status": "ok",
        "chunks": len(index.chunks) if index else 0,
        "llm": model_name() if llm_enabled() else "disabled (retrieval-only mode)",
    }


@app.post("/api/ask")
def ask(body: AskRequest, request: Request):
    check_rate_limit(client_ip(request))
    passages = state["index"].search(body.question, k=body.top_k)

    def events():
        yield sse({"type": "sources", "sources": passages})
        if not llm_enabled():
            yield sse({
                "type": "token",
                "text": "LLM is disabled on this deployment (no API key). "
                        "Showing the most relevant passages only.",
            })
        else:
            try:
                for text in stream_answer(body.question, passages):
                    yield sse({"type": "token", "text": text})
            except Exception:  # don't hang the stream, but don't leak internals either
                log.exception("LLM call failed")
                yield sse({"type": "error",
                           "message": "The AI service is unavailable right now. Please try again."})
        yield sse({"type": "done"})

    return StreamingResponse(events(), media_type="text/event-stream")


@app.get("/")
def home():
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
