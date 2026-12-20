import json
from contextlib import nullcontext
import os
from typing import Annotated, Literal

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from support import agent, sandbox, tools
from support.db import connect, ROOT
from support.llm import provider_status

app = FastAPI(title="Northline Market Support", version="1.0")


class SessionRequest(BaseModel):
    customer: int = Field(gt=0, le=5000)


class SessionResponse(BaseModel):
    token: str


class Message(BaseModel):
    query: str = Field(min_length=1, max_length=2000)


class Reply(BaseModel):
    intent: str
    answer: str
    evidence: list[dict] = []
    facts: dict = {}
    proposal: tools.Proposal | None = None
    trace: list[str]
    selected_tools: list[str] = []
    latency_ms: float
    generation: str | None = None


class Decision(BaseModel):
    choice: Literal["approve", "reject", "modify"]
    address: str | None = Field(default=None, min_length=8, max_length=250)


class DecisionResult(BaseModel):
    status: str
    message: str | None = None
    answer: str | None = None
    order: int | None = None
    refund_id: int | None = None
    ticket_id: int | None = None
    cents: int | None = None
    category: str | None = None
    proposal: tools.Proposal | None = None


Authorization = Annotated[str, Header()]


def bearer(header):
    scheme, _, token = header.partition(" ")
    if scheme.lower() != "bearer" or not token:
        raise HTTPException(401, "A demo session bearer token is required")
    return token


def isolated():
    return os.getenv("SUPPORT_ISOLATED_DEMO", "1") == "1"


def visitor_scope(authorization):
    token = bearer(authorization)
    return sandbox.visitor(token) if isolated() else nullcontext(token)


@app.exception_handler(LookupError)
async def not_found(_, error):
    return JSONResponse({"detail": str(error)}, status_code=404)


@app.exception_handler(agent.Conflict)
async def conflict(_, error):
    return JSONResponse({"detail": str(error)}, status_code=409)


@app.exception_handler(ValueError)
async def invalid(_, error):
    return JSONResponse({"detail": str(error)}, status_code=422)


@app.get("/health")
def health():
    with connect() as db:
        try:
            ready = db.execute("SELECT 1 FROM customers LIMIT 1").fetchone()
        except Exception:
            ready = False
    if not ready:
        raise HTTPException(503, "Initialize the demo database")
    return {"status": "ready"}


@app.get("/provider")
def provider():
    return provider_status()


@app.post("/sessions", response_model=SessionResponse, status_code=201)
def start(request: SessionRequest):
    try:
        return {"token": sandbox.start(request.customer) if isolated() else agent.start(request.customer)}
    except OverflowError as error:
        raise HTTPException(503, str(error)) from error


@app.post("/messages", response_model=Reply)
def send(request: Message, authorization: Authorization):
    with visitor_scope(authorization) as token:
        return agent.message(token, request.query)


@app.get("/history")
def history(authorization: Authorization):
    with visitor_scope(authorization) as token, connect() as db:
        state = agent.session(db, token)
        return {"history": json.loads(state["history"]), "pending": json.loads(state["pending"]) if state["pending"] else None}


@app.post("/proposals/{identifier}", response_model=DecisionResult, response_model_exclude_none=True)
def decide(identifier: str, request: Decision, authorization: Authorization):
    with visitor_scope(authorization) as token:
        return agent.decision(token, identifier, request.choice, request.address)


@app.get("/orders")
def orders(authorization: Authorization):
    with visitor_scope(authorization) as token, connect() as db:
        return tools.orders(db, agent.session(db, token)["customer"])


@app.get("/tickets")
def tickets(authorization: Authorization):
    with visitor_scope(authorization) as token, connect() as db:
        return tools.tickets(db, agent.session(db, token)["customer"])


@app.get("/products")
def products(category: str = ""):
    with connect() as db:
        return tools.catalogue(db, category[:100])


@app.get("/evaluation")
def evaluation():
    results = ROOT / "results"
    followup = results / "followup"
    path = followup / "summary.json"
    if not path.exists():
        path = results / "summary.json"
    report = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    live = followup / "live-summary.json"
    if live.exists():
        report["live"] = json.loads(live.read_text(encoding="utf-8"))["variants"]
    return report

