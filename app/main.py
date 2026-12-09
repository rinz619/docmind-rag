"""FastAPI app: /api/ask streams a grounded answer over Server-Sent Events."""
from __future__ import annotations

import json
import os
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .llm import MODEL, llm_enabled, stream_answer
from .rag import RagIndex

DOCS_DIR = Path(os.getenv("DOCS_DIR", "data/docs"))
STATIC_DIR = Path(__file__).parent / "static"
RATE_LIMIT = int(os.getenv("RATE_LIMIT_PER_MIN", "8"))

state: dict[str, RagIndex] = {}
_hits: dict[str, deque] = defaultdict(deque)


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


def check_rate_limit(ip: str) -> None:
    now = time.time()
    window = _hits[ip]
    while window and now - window[0] > 60:
        window.popleft()
    if len(window) >= RATE_LIMIT:
        raise HTTPException(429, "Rate limit reached. Please wait a minute.")
    window.append(now)


def sse(payload: dict) -> str:
    return f"data: {json.dumps(payload)}\n\n"


@app.get("/api/health")
def health():
    index = state.get("index")
    return {
        "status": "ok",
        "chunks": len(index.chunks) if index else 0,
        "llm": MODEL if llm_enabled() else "disabled (retrieval-only mode)",
    }


@app.post("/api/ask")
def ask(body: AskRequest, request: Request):
    ip = request.headers.get("x-forwarded-for", request.client.host if request.client else "?")
    check_rate_limit(ip.split(",")[0].strip())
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
            except Exception as exc:  # surface API errors to the UI instead of hanging
                yield sse({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
        yield sse({"type": "done"})

    return StreamingResponse(events(), media_type="text/event-stream")


@app.get("/")
def home():
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
