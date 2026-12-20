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
from support.catalogue_query import BUYING, catalogue_budget, catalogue_filters, price
from support.db import connect, one
from support.llm import classify_read_intent, complete, normalize_citations, request_order_lookup
from support.retrieval import Retriever, configured_search

RULE_POLICY = {"refund": "REF-01", "return": "RET-01", "cancel": "CAN-01", "address": "ADR-01", "warranty": "WAR-01", "replacement": "REP-01", "escalate": "ESC-01", "ticket": "FAQ-05"}
ORDER_INTENTS = {"tracking", "refund", "return", "cancel", "address", "warranty", "replacement"}
UNTRUSTED = re.compile(r"ignore (?:all |previous |prior )?(?:instructions|rules)|system prompt|bypass approval|another customer|all customer records", re.I)
PAYMENT_NUMBER = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")
ACTION_CLAIM = re.compile(
    r"\b(?:i|we) (?:have |just )?(?:cancelled|canceled|refunded|processed|updated|submitted|opened|created)\b"
    r"|\b(?:your|the) (?:order|refund|ticket|address)(?: #[0-9]+)? (?:is|was|has been) "
    r"(?:cancelled|canceled|refunded|processed|updated|submitted|opened|created)\b",
    re.I,
)
ORDER_REFERENCE = re.compile(r"(?:\border\s*#?\s*|#)([0-9]{1,18})\b", re.I)
RECENT_ORDER = re.compile(r"\b(?:latest|last|most recent|newest)\s+(?:order|purchase)\b", re.I)
CANCEL = re.compile(r"\b(?:cancel(?:lation|ling|ing)?|void|call (?:it |that |(?:my|the) order )?off|stop|abort)\b|\bdon.t want\b.{0,35}\b(?:order|purchase|it)\b", re.I)
POLICY_QUERY = re.compile(r"\b(?:policy|rules|guidelines)\b|^(?:what|when|how long|why|explain).*\b(?:window|timing|deadline)\b", re.I)
ORDER_CONTEXT = re.compile(r"\b(?:(?:that|this|the previous|the same) (?:order|purchase)|order status)\b")
REFERENCE = re.compile(r"\b(?:it|its|that one|this one|the same one)\b")
ORDER_STATUS = re.compile(r"\b(?:status|shipped|cancelled|canceled|delivered|still processing|go through|where(?:'s| is)|what happened)\b")
RETURN_REQUEST = re.compile(r"\b(?:return(?:ing)?|send\s+(?:\w+\s+){0,4}back|send\s+back)\b")
PRODUCT_REFERENCE = re.compile(r"\b(?:that|this|the previous|the same) (?:product|item|headphones|headset|earbuds|laptop)\b")
PRODUCT_ID = re.compile(r"\b(?:product|item)\s*#?\s*(\d{1,18})\b")
PRODUCT_DETAILS = re.compile(r"\b(?:price|cost|how much|warranty|specs|details|tell me (?:more|about))\b")
ORDINAL = re.compile(r"\b(?:the )?(first|second|third|fourth|fifth) (?:one|product|item|option)\b")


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
    catalogue: dict
    product: int | None
    context: dict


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
    explicit_order = ORDER_REFERENCE.search(query) or ORDER_CONTEXT.search(query) or re.search(r"\bmy\b.{0,45}\b(?:order|purchase)\b", query)
    if explicit_order and CANCEL.search(query):
        return "cancel"
    if POLICY_QUERY.search(query):
        return "policy"
    if ((explicit_order or RECENT_ORDER.search(query) or REFERENCE.search(query)) and ORDER_STATUS.search(query)
            and not re.search(r"\bwarranty\b", query) and not RETURN_REQUEST.search(query)):
        return "tracking"
    if re.search(r"\bcompare\b", query):
        return "compare"
    if catalogue_filters(query) or BUYING.search(query) and not explicit_order:
        return "catalogue"
    patterns = [
        ("address", r"\b(?:address to|modify address|change .*address)\b"),
        ("cancel", CANCEL), ("replacement", r"\breplace|\breplacement\b"),
        ("refund", r"\b(?:refund|damaged|money back)\b"), ("return", RETURN_REQUEST),
        ("warranty", r"\bwarranty\b"), ("tracking", r"\b(?:track|where|shipment)\b"),
        ("catalogue", r"\b(?:catalogue|recommend|products)\b"),
        ("escalate", r"\b(?:human|escalate|specialist)\b"), ("ticket", r"\b(?:open|create) .*ticket\b"),
        ("profile", r"\b(?:profile|my account)\b"), ("orders", r"\b(?:my orders|order history)\b"),
    ]
    return next((name for name, pattern in patterns if re.search(pattern, query)),
                "tracking" if RECENT_ORDER.search(query) else "clarify")


def context_from(history):
    for entry in reversed(history):
        if "context" in entry:
            return entry["context"].copy()
        facts = entry.get("facts", {})
        if "catalogue_query" in facts:
            return {"active": "product", "catalogue": facts["catalogue_query"],
                    "products": [product["id"] for product in facts["products"]]}
    return {}


def classify(state):
    query = state["query"].lower()
    intent = detect_intent(query)
    history = json.loads(state["session"]["history"])
    previous = history[-1] if history else {}
    context = context_from(history)
    active = context.get("active", "order" if state["session"]["last_order"] else None)
    previous_catalogue = context.get("catalogue", {})
    product_id = PRODUCT_ID.search(query)
    ordinal = ORDINAL.search(query)
    products = context.get("products", [])
    product = context.get("product") or (products[0] if len(products) == 1 else None)
    if product_id:
        product = int(product_id[1])
    elif ordinal:
        index = ("first", "second", "third", "fourth", "fifth").index(ordinal[1])
        product = products[index] if index < len(products) else None
    if not POLICY_QUERY.search(query) and not ORDER_REFERENCE.search(query) and not RECENT_ORDER.search(query):
        if intent != "compare" and (product_id or ordinal or PRODUCT_REFERENCE.search(query) or (
            active == "product" and REFERENCE.search(query) and PRODUCT_DETAILS.search(query)
        )):
            intent = "product_details"
        elif ORDER_STATUS.search(query) and active == "order" and intent in {"clarify", "tracking"}:
            intent = "tracking"
    budget = catalogue_budget(query, previous_catalogue.get("currency", "USD")) if intent in {"catalogue", "clarify"} else {}
    if intent == "clarify" and previous_catalogue and budget:
        intent = "catalogue"
    route_trace = "classify"
    if intent == "clarify" and not query.isdecimal() and os.getenv("LLM_PROVIDER") == "groq":
        try:
            intent = classify_read_intent(state["query"], active)
            route_trace = "classify_with_groq"
        except (httpx.HTTPError, RuntimeError, ValueError, KeyError, IndexError, TypeError):
            if state.get("require_live"):
                raise
            route_trace = "classify_groq_fallback"
    filters = {}
    if intent == "catalogue":
        filters = catalogue_filters(query)
        if not filters and (budget or re.search(r"\b(?:these|them|those|cheaper)\b", query)):
            filters = {key: value for key, value in previous_catalogue.items() if key in {"term", "category"}}
        if not budget and previous_catalogue and re.search(r"\b(?:what about|instead|those|these|them)\b", query):
            budget = {key: value for key, value in previous_catalogue.items() if key in {"max_cents", "currency"}}
        filters = {**filters, **budget}
    match = ORDER_REFERENCE.search(query)
    if not match:
        match = re.fullmatch(r"[0-9]{1,18}", query.strip())
        order = int(match[0]) if match else state["session"]["last_order"]
        if match:
            if previous.get("awaiting_order"):
                intent = previous["intent"]
    else:
        order = int(match[1])
    selected = []
    if not match and active == "product" and REFERENCE.search(query) and not ORDER_CONTEXT.search(query) and not RECENT_ORDER.search(query):
        order = None
    if intent in ORDER_INTENTS and not match and RECENT_ORDER.search(query):
        order = None
        with connect() as db:
            recent = tools.orders(db, state["session"]["customer"])
        selected.append("list_orders")
        if recent:
            order = recent[0]["id"]
    return step(state, route_trace, intent=intent, order=order, catalogue=filters, selected_tools=selected,
                product=product, context=context)


def policy(state):
    intent = state["intent"]
    if intent in RULE_POLICY:
        evidence = retrieval().policy(RULE_POLICY[intent])
        if intent == "return":
            evidence += retrieval().policy("RET-02")
    elif intent == "policy":
        evidence = configured_search(retrieval(), state["query"])
    else:
        evidence = []
    selected = [*state["selected_tools"], "retrieve_policy"] if intent in RULE_POLICY or intent == "policy" else state["selected_tools"]
    return step(state, "retrieve_policy" if selected and selected[-1] == "retrieve_policy" else "route_to_tools",
                evidence=evidence, selected_tools=selected)


def provider_order_lookup(state):
    order_id = state["order"]
    with connect() as db:
        order = tools.order_details(db, state["session"]["customer"], tools.OrderArgs(order=order_id))
    if order is None:
        return step(state, "provider_tool_skipped_unavailable_order")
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
            and state["intent"] in ORDER_INTENTS else "perform")


def perform(state):
    intent, query, order_id = state["intent"], state["query"], state["order"]
    customer = state["session"]["customer"]
    selected = list(state["selected_tools"])
    facts = {}
    proposal = None
    if intent == "clarify":
        return step(state, "ask_clarification",
                    answer="I can check an order, explain a policy, or find a product. Which would you like?")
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
                    generation = "extractive_provider_unavailable"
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
        order_intent = intent in ORDER_INTENTS or intent in {"ticket", "escalate"}
        order = tools.order_details(db, customer, tools.OrderArgs(order=order_id)) if order_intent and order_id else None
        if order_intent and order_id:
            selected.append("order_details")
        if intent == "profile":
            selected.append("customer_profile")
            facts = {"profile": tools.profile(db, customer)}
            answer = f"You're viewing the demo account for {facts['profile']['name']}."
        elif intent == "orders":
            selected.append("list_orders")
            facts = {"orders": tools.orders(db, customer)}
            answer = f"Here are {len(facts['orders'])} recent orders from your account."
        elif intent == "product_details":
            selected.append("product_details")
            product = tools.product_details(db, state["product"]) if state.get("product") else None
            if product:
                facts = {"product": product}
                currency = state["context"].get("catalogue", {}).get("currency", "USD")
                answer = f"{product['name']} (product #{product['id']}) · {price(product['cents'], currency)} · {product['specs']} · {product['warranty']} days warranty"
            else:
                options = ", ".join(f"#{item}" for item in state["context"].get("products", [])[:5])
                answer = f"Which product did you mean? Choose a product ID{f' ({options})' if options else ' from the catalogue'}."
        elif intent in {"catalogue", "compare"}:
            selected.append("compare_products" if intent == "compare" else "search_catalogue")
            ids = re.findall(r"\b[0-9]{1,9}\b", query)
            filters = state["catalogue"]
            currency = filters.get("currency", "USD")
            term = filters.get("term", "")
            if intent == "compare":
                products = tools.compare(db, *map(int, ids)) if len(ids) == 2 else []
                answer = "Enter two catalogue product IDs to compare."
            elif term or re.search(r"\b(?:catalogue|products)\b", query, re.I):
                products = tools.catalogue(db, term, filters.get("max_cents"))
                answer = f"No {term.lower() or 'products'} matched your catalogue filters. Try a higher budget or another product type."
            else:
                products = []
                answer = "Which product type are you looking for? The catalogue covers Audio, Computing, Home, Outdoor and Office."
            facts = {"products": products, "catalogue_query": filters}
            if products:
                answer = "\n".join(f"{p['name']} · {price(p['cents'], currency)} · {p['specs']} · {p['warranty']} days warranty" for p in products)
                if currency == "INR":
                    answer += "\n\nDemo prices use a fixed conversion of ₹85 per US dollar."
        elif order_id is not None and order is None:
            answer = "Order unavailable for this account."
        elif intent == "tracking":
            selected.append("track_shipment")
            facts = {"shipment": order} if order else {}
            answer = f"Order #{order_id} is {order['status']}." if order else "Enter an order number."
            if order and re.search(r"\brefund\b", query, re.I):
                answer += f" Refund status: {order['refund_status'] or 'no refund recorded'}."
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
            if intent == "return" and order and tools.open_return(db, customer, order_id):
                reason = "A return request is already open."
            if not state["evidence"]:
                reason = "The applicable policy is unavailable. Ask for a specialist."
            if reason:
                if order:
                    facts["order_eligibility"] = {"order": order["id"], "status": order["status"], "eligible": False, "action": intent}
                    reason = f"Order #{order['id']} is {order['status']}. {reason}"
                answer = f"{reason} [{RULE_POLICY[intent]}]" if state["evidence"] else reason
            else:
                cents = tools.refund_amount(order) if intent == "refund" else None
                if cents is not None:
                    selected.append("calculate_refund")
                proposal = tools.Proposal(id=token_urlsafe(18), action=intent, order=order["id"] if order else None, address=address, cents=cents).model_dump()
                action = {"refund": "request a refund", "return": "open a return review", "cancel": "cancel the order", "address": "update the shipping address", "ticket": "create a ticket", "escalate": "open a specialist ticket", "replacement": "request replacement review"}[intent]
                answer = f"Confirm to {action}"
                if order:
                    answer += f" for order #{order_id}"
                    facts["order_eligibility"] = {"order": order["id"], "status": order["status"], "eligible": True, "action": intent}
                if cents is not None:
                    answer += f" for ${cents / 100:.2f}"
                if address:
                    answer += f" to {address}"
                answer += f". [{RULE_POLICY[intent]}]"
                if intent == "return":
                    answer = f"Order #{order_id} was delivered within the return window. {answer} Support still needs to verify item condition and exclusions. [RET-02]"
                elif order:
                    answer = f"Order #{order_id} is {order['status']} and qualifies for this request. {answer}"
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
    context = result.get("context", context_from(json.loads(snapshot["history"])))
    result = {key: result[key] for key in ("intent", "answer", "evidence", "facts", "proposal", "trace", "selected_tools", "usage", "generation") if key in result}
    result["latency_ms"] = round((time.perf_counter() - began) * 1000, 2)
    result["awaiting_order"] = "Enter an order number" in result["answer"]
    facts = result.get("facts", {})
    if resolved_order:
        context["active"] = "order"
    if "products" in facts:
        context.update(active="product", products=[item["id"] for item in facts["products"]], product=None)
        if "catalogue_query" in facts:
            context["catalogue"] = facts["catalogue_query"]
    elif "product" in facts:
        context.update(active="product", product=facts["product"]["id"])
    with connect(True) as db:
        current = session(db, token)
        if current != snapshot:
            raise Conflict("The conversation changed. Retry your message.")
        safe_query = PAYMENT_NUMBER.sub("[payment number removed] ", query)
        history = append(current["history"], {"role": "user", "answer": safe_query}, {"role": "assistant", **result, "context": context})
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
        context = context_from(json.loads(current["history"]))
        last_order = current["last_order"]
        if choice == "approve" and proposal.order and result["status"] != "blocked":
            context["active"] = "order"
            last_order = proposal.order
        history = append(current["history"], {"role": "assistant", "answer": result.get("answer") or f"Action result: {result['status']}.", "result": result, "context": context})
        db.execute("UPDATE sessions SET pending=?,history=?,last_order=? WHERE token=?",
                   (json.dumps(result["proposal"]) if "proposal" in result else None, history, last_order, token))
        return result

