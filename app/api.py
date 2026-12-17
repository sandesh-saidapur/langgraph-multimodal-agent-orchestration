"""
Phase 5: the agent as a web API.

Endpoints:
  GET  /health                 -> is the service up?
  POST /ask                    -> ask a question, optionally with an image
  POST /review/{thread_id}     -> approve or reject a paused answer
  GET  /trace/{thread_id}      -> per-node latency, tokens and cost of a thread

Run locally:
  uvicorn api:app --reload        (from the app/ folder)
Then open http://127.0.0.1:8000/docs for the interactive page.
"""

import json
import logging
import os
import shutil
import uuid
from typing import Literal, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from langgraph.types import Command
from pydantic import BaseModel

from checkpointer import make_checkpointer
from graph import build_graph, initial_state
from tracing import summarize

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.environ.get("UPLOAD_DIR", os.path.join(BASE_DIR, "uploads"))
os.makedirs(UPLOAD_DIR, exist_ok=True)

graph = build_graph(checkpointer=make_checkpointer())
logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"))
logger = logging.getLogger("agent")

app = FastAPI(
    title="LangGraph multimodal agent",
    version="0.9.0",
    description="A supervisor-driven agent that answers questions about text and images, "
                "with a human approval step for image-based answers.",
)


class Decision(BaseModel):
    decision: Literal["approve", "reject"]


class AskResponse(BaseModel):
    thread_id: str
    status: Literal["complete", "awaiting_review"]
    answer: Optional[str] = None
    draft_for_review: Optional[str] = None
    trace: Optional[dict] = None


def _config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def _trace_summary(thread_id: str) -> dict:
    trace = graph.get_state(_config(thread_id)).values.get("trace", [])
    summary = summarize(trace)
    logger.info(json.dumps({"thread_id": thread_id, **summary}))
    return summary


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(question: str = Form(..., min_length=1, max_length=500),
        image: Optional[UploadFile] = File(None)) -> AskResponse:
    thread_id = str(uuid.uuid4())

    image_path = None
    if image is not None:
        # Keep only the file name, never a path the client chose.
        safe_name = os.path.basename(image.filename or "upload.jpg")
        image_path = os.path.join(UPLOAD_DIR, f"{thread_id}_{safe_name}")
        with open(image_path, "wb") as out:
            shutil.copyfileobj(image.file, out)

    result = graph.invoke(initial_state(question, image_path), _config(thread_id))

    if "__interrupt__" in result:
        draft = result["__interrupt__"][0].value["draft"]
        return AskResponse(thread_id=thread_id, status="awaiting_review",
                           draft_for_review=draft, trace=_trace_summary(thread_id))
    return AskResponse(thread_id=thread_id, status="complete", answer=result["final"],
                       trace=_trace_summary(thread_id))


@app.post("/review/{thread_id}", response_model=AskResponse)
def review(thread_id: str, body: Decision) -> AskResponse:
    snapshot = graph.get_state(_config(thread_id))
    if not snapshot.next:
        raise HTTPException(status_code=404,
                            detail="No paused answer found for this thread_id.")
    result = graph.invoke(Command(resume=body.decision), _config(thread_id))
    return AskResponse(thread_id=thread_id, status="complete", answer=result["final"],
                       trace=_trace_summary(thread_id))


@app.get("/trace/{thread_id}")
def trace(thread_id: str) -> dict:
    snapshot = graph.get_state(_config(thread_id))
    spans = snapshot.values.get("trace") if snapshot.values else None
    if not spans:
        raise HTTPException(status_code=404, detail="No trace found for this thread_id.")
    return {"thread_id": thread_id, "status": "awaiting_review" if snapshot.next else "complete",
            "summary": summarize(spans), "spans": spans}
