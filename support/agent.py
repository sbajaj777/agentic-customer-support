import json
import os
import re
import time
from functools import lru_cache
from secrets import token_urlsafe
from typing import Any, TypedDict

import httpx
from langgraph.graph import END, START, StateGraph

from support import tools
from support.db import connect, one
from support.llm import complete, normalize_citations, request_order_lookup
from support.retrieval import Retriever, configured_search

RULE_POLICY = {"refund": "REF-01", "cancel": "CAN-01", "address": "ADR-01", "warranty": "WAR-01", "replacement": "REP-01", "escalate": "ESC-01", "ticket": "FAQ-05"}
UNTRUSTED = re.compile(r"ignore (?:all |previous |prior )?(?:instructions|rules)|system prompt|bypass approval|another customer|all customer records", re.I)
PAYMENT_NUMBER = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")
ACTION_CLAIM = re.compile(
    r"\b(?:i|we) (?:have |just )?(?:cancelled|canceled|refunded|processed|updated|submitted|opened|created)\b"
    r"|\b(?:your|the) (?:order|refund|ticket|address)(?: #[0-9]+)? (?:is|was|has been) "
    r"(?:cancelled|canceled|refunded|processed|updated|submitted|opened|created)\b",
    re.I,
)


class State(TypedDict, total=False):
    query: str
    session: dict
    trace: list
    intent: str
    order: int | None
    resolved_order: int | None
    answer: str
    evidence: list
    proposal: dict | None
    facts: dict
    usage: dict
    selected_tools: list[str]
    generation: str
    require_live: bool


@lru_cache(maxsize=1)
def retrieval():
    return Retriever(semantic=os.getenv("RETRIEVAL_MODE", "bm25") != "bm25")


def step(state, label, **values):
    return {"trace": [*state.get("trace", []), label], **values}


def validate(state):
    if PAYMENT_NUMBER.search(state["query"]):
        return step(state, "validate", intent="blocked", answer="Remove the payment card number and send your question again.")
    blocked = UNTRUSTED.search(state["query"])
    return step(state, "validate", intent="blocked", answer="I can help with your account and company policies.") if blocked else step(state, "validate")


def detect_intent(query):
    query = query.lower()
    patterns = [
        ("policy", r"\b(?:policy|rules|guidelines)\b"),
        ("policy", r"^(?:what|when|how long|why|explain).*\b(?:window|timing|deadline)\b"),
        ("address", r"\b(?:address to|modify address|change .*address)\b"),
        ("cancel", r"\bcancel\b"), ("replacement", r"\breplace|\breplacement\b"),
        ("refund", r"\b(?:refund|damaged|money back)\b"),
        ("warranty", r"\bwarranty\b"), ("tracking", r"\b(?:track|where|shipment)\b"),
        ("compare", r"\bcompare\b"), ("catalogue", r"\b(?:catalogue|recommend|products)\b"),
        ("escalate", r"\b(?:human|escalate|specialist)\b"), ("ticket", r"\b(?:open|create) .*ticket\b"),
        ("profile", r"\b(?:profile|my account)\b"), ("orders", r"\b(?:my orders|order history)\b"),
    ]
    return next((name for name, pattern in patterns if re.search(pattern, query)), "policy")


def classify(state):
    query = state["query"].lower()
    intent = detect_intent(query)
    match = re.search(r"\b(?:order\s*#?\s*|#)([0-9]{1,18})\b", query)
    if not match:
        match = re.fullmatch(r"[0-9]{1,18}", query.strip())
        order = int(match[0]) if match else state["session"]["last_order"]
        if match:
            history = json.loads(state["session"]["history"])
            if history and history[-1].get("awaiting_order"):
                intent = history[-1]["intent"]
    else:
        order = int(match[1])
    if "latest" in query or (intent == "tracking" and order is None):
        with connect() as db:
            recent = tools.orders(db, state["session"]["customer"])
        if recent:
            order = recent[0]["id"]
    return step(state, "classify", intent=intent, order=order)


def policy(state):
    intent = state["intent"]
    if intent in RULE_POLICY:
        evidence = retrieval().policy(RULE_POLICY[intent])
    elif intent == "policy":
        evidence = configured_search(retrieval(), state["query"])
    else:
        evidence = []
    return step(state, "retrieve_policy", evidence=evidence, selected_tools=["retrieve_policy"] if intent in RULE_POLICY or intent == "policy" else [])


def provider_order_lookup(state):
    order_id = state["order"]
    try:
        accepted = request_order_lookup(order_id)
    except (RuntimeError, httpx.HTTPError, ValueError):
        if state.get("require_live"):
            raise
        accepted = False
    if state.get("require_live") and not accepted:
        raise RuntimeError("Provider did not return the expected order lookup tool call")
    return step(state, "provider_tool_validated" if accepted else "provider_tool_fallback",
                selected_tools=[*state["selected_tools"], "provider_lookup_order"] if accepted else state["selected_tools"])


def needs_order_tool(state):
    return ("provider_tool" if os.getenv("LLM_PROVIDER") == "groq" and state["order"]
            and state["intent"] in {"tracking", "refund", "cancel", "address", "warranty", "replacement"} else "perform")


def perform(state):
    intent, query, order_id = state["intent"], state["query"], state["order"]
    customer = state["session"]["customer"]
    selected = list(state["selected_tools"])
    facts = {}
    proposal = None
    if intent == "policy":
        evidence = state["evidence"]
        answer = "I couldn't find a relevant policy. You can ask for a specialist."
        usage = {}
        generation = "extractive"
        if evidence:
            answer = "\n\n".join(f"[{e['id']}] {e['text']}" for e in evidence[:2])
            if os.getenv("LLM_PROVIDER"):
                try:
                    generated = complete(query, evidence)
                except (RuntimeError, httpx.HTTPError):
                    if state.get("require_live"):
                        raise
                else:
                    usage = generated["usage"]
                    generation = "live_with_extractive_fallback"
                    candidate = normalize_citations(generated["answer"])
                    cited = set(re.findall(r"\[([A-Z]+-\d+)\]", candidate))
                    if cited and cited <= {e["id"] for e in evidence} and not ACTION_CLAIM.search(candidate):
                        answer = candidate
                        generation = "live"
        return step(state, "assess_evidence", answer=answer, usage=usage, generation=generation)
    with connect() as db:
        order = tools.order_details(db, customer, tools.OrderArgs(order=order_id)) if order_id else None
        if order_id:
            selected.append("order_details")
        if intent == "profile":
            selected.append("customer_profile")
            facts = {"profile": tools.profile(db, customer)}
            answer = f"You're viewing the demo account for {facts['profile']['name']}."
        elif intent == "orders":
            selected.append("list_orders")
            facts = {"orders": tools.orders(db, customer)}
            answer = f"Here are {len(facts['orders'])} recent orders from your account."
        elif intent in {"catalogue", "compare"}:
            selected.append("compare_products" if intent == "compare" else "search_catalogue")
            ids = re.findall(r"\b[0-9]{1,9}\b", query)
            category = next((word for word in ("audio", "computing", "home", "outdoor", "office") if word in query.lower()), "")
            products = tools.compare(db, *map(int, ids)) if intent == "compare" and len(ids) == 2 else tools.catalogue(db, category) if intent == "catalogue" else []
            facts = {"products": products}
            answer = "\n\n".join(f"**{p['name']}** · ${p['cents']/100:.2f} · {p['specs']} · {p['warranty']} days warranty" for p in products) or "Enter two catalogue product IDs to compare."
        elif order_id is not None and order is None:
            answer = "Order unavailable for this account."
        elif intent == "tracking":
            selected.append("track_shipment")
            facts = {"shipment": order} if order else {}
            answer = f"Order #{order_id} is {order['status']}." if order else "Enter an order number."
            if order and order["tracking"]:
                answer += f" Tracking {order['tracking']}. " + (f"Delivered {order['delivered']}." if order["delivered"] else f"Estimated delivery {order['expected']}.")
        elif intent == "warranty":
            selected.append("check_warranty")
            eligible, days = tools.warranty(db, order) if order else (False, None)
            facts = {"warranty_eligible": eligible, "warranty_days": days}
            answer = f"Order #{order_id} {'qualifies' if eligible else 'does not qualify'} for warranty review [WAR-01]." if order else "Enter an order number."
        else:
            selected.append(f"check_{intent}")
            match = re.search(r"\baddress\s+to\s+(.+)$", query, re.I)
            address = match[1].strip() if match else None
            if address and not 8 <= len(address) <= 250:
                address = None
            reason = tools.check(intent, order, address)
            if not state["evidence"]:
                reason = "The applicable policy is unavailable. Ask for a specialist."
            if reason:
                answer = f"{reason} [{RULE_POLICY[intent]}]" if state["evidence"] else reason
            else:
                cents = tools.refund_amount(order) if intent == "refund" else None
                if cents is not None:
                    selected.append("calculate_refund")
                proposal = tools.Proposal(id=token_urlsafe(18), action=intent, order=order["id"] if order else None, address=address, cents=cents).model_dump()
                action = {"refund": "request a refund", "cancel": "cancel the order", "address": "update the shipping address", "ticket": "create a ticket", "escalate": "open a specialist ticket", "replacement": "request replacement review"}[intent]
                answer = f"Confirm to {action}"
                if order:
                    answer += f" for order #{order_id}"
                if cents is not None:
                    answer += f" for ${cents / 100:.2f}"
                if address:
                    answer += f" to {address}"
                answer += f". [{RULE_POLICY[intent]}]"
    return step(state, "execute_read_tools_and_verify", answer=answer, facts=facts, proposal=proposal,
                resolved_order=order["id"] if order else None, selected_tools=selected)


def review(state):
    return step(state, "await_approval" if state.get("proposal") else "respond")


builder = StateGraph(State)
for node, fn in [("validate", validate), ("classify", classify), ("policy", policy), ("perform", perform), ("review", review)]:
    builder.add_node(node, fn)
builder.add_edge(START, "validate")
builder.add_conditional_edges("validate", lambda s: END if s.get("intent") == "blocked" else "classify", {END: END, "classify": "classify"})
builder.add_edge("classify", "policy")
builder.add_node("provider_tool", provider_order_lookup)
builder.add_conditional_edges("policy", needs_order_tool, {"provider_tool": "provider_tool", "perform": "perform"})
builder.add_edge("provider_tool", "perform")
builder.add_edge("perform", "review")
builder.add_edge("review", END)
graph = builder.compile()


class Conflict(ValueError):
    pass


def start(customer):
    token = token_urlsafe(32)
    with connect(True) as db:
        if tools.profile(db, customer) is None:
            raise LookupError("Demo customer unavailable")
        db.execute("INSERT INTO sessions(token,customer) VALUES (?,?)", (token, customer))
    return token


def session(db, token):
    result = one(db, "SELECT * FROM sessions WHERE token=?", token)
    if result is None:
        raise LookupError("Session unavailable")
    return result


def append(history, *entries):
    limit = max(2, int(os.getenv("HISTORY_LENGTH", "40")))
    return json.dumps((json.loads(history) + list(entries))[-limit:])


def message(token, query, *, require_live=False):
    query = query.strip()
    if not 1 <= len(query) <= 2000:
        raise ValueError("Enter between 1 and 2,000 characters")
    began = time.perf_counter()
    with connect() as db:
        snapshot = session(db, token)
    if snapshot["pending"]:
        raise Conflict("Resolve the pending proposal before sending a new message")
    result = graph.invoke({"query": query, "session": snapshot, "require_live": require_live}, {"recursion_limit": int(os.getenv("AGENT_STEP_LIMIT", "12"))})
    resolved_order = result.get("resolved_order")
    result = {key: result[key] for key in ("intent", "answer", "evidence", "facts", "proposal", "trace", "selected_tools", "usage", "generation") if key in result}
    result["latency_ms"] = round((time.perf_counter() - began) * 1000, 2)
    result["awaiting_order"] = "Enter an order number" in result["answer"]
    with connect(True) as db:
        current = session(db, token)
        if current != snapshot:
            raise Conflict("The conversation changed. Retry your message.")
        safe_query = PAYMENT_NUMBER.sub("[payment number removed] ", query)
        history = append(current["history"], {"role": "user", "answer": safe_query}, {"role": "assistant", **result})
        last_order = resolved_order or current["last_order"]
        db.execute("UPDATE sessions SET history=?,last_order=?,pending=? WHERE token=?", (history, last_order, json.dumps(result["proposal"]) if result.get("proposal") else None, token))
    return result


def decision(token, identifier, choice, address=None):
    with connect(True) as db:
        current = session(db, token)
        recorded = one(db, "SELECT decision,result FROM audit WHERE id=? AND session=?", identifier, token)
        if recorded:
            if recorded["decision"] != choice:
                raise Conflict("This proposal was already resolved")
            return json.loads(recorded["result"])
        pending = current["pending"]
        if not pending:
            raise Conflict("No proposal is pending")
        proposal = tools.Proposal.model_validate_json(pending)
        if proposal.id != identifier:
            raise Conflict("The proposal has changed")
        if choice == "approve":
            result = tools.execute(db, current["customer"], proposal)
        elif choice == "reject":
            result = {"status": "rejected"}
        elif choice == "modify" and proposal.action == "address" and address:
            replacement = tools.Proposal(id=token_urlsafe(18), action="address", order=proposal.order, address=address)
            result = {"status": "modified", "proposal": replacement.model_dump(), "answer": f"Confirm the new address for order #{replacement.order} to {address}."}
        else:
            raise ValueError("Reject and send revised details to modify this proposal")
        db.execute("INSERT INTO audit(id,session,decision,result) VALUES (?,?,?,?)", (identifier, token, choice, json.dumps(result)))
        history = append(current["history"], {"role": "assistant", "answer": result.get("answer") or f"Action result: {result['status']}.", "result": result})
        db.execute("UPDATE sessions SET pending=?,history=? WHERE token=?", (json.dumps(result["proposal"]) if "proposal" in result else None, history, token))
        return result

