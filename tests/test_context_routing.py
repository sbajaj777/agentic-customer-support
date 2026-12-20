import httpx
import pytest

from scripts.seed import seed
from support import agent, db, llm
from support.api import app


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DATA", tmp_path)
    monkeypatch.setenv("LLM_PROVIDER", "")
    monkeypatch.setenv("HISTORY_LENGTH", "2")
    seed()


@pytest.mark.parametrize(("query", "intent"), [
    ("Current status now of order 1?", "tracking"),
    ("Did my latest purchase ship?", "tracking"),
    ("Could you void my last order?", "cancel"),
    ("Can I call off order 1?", "cancel"),
    ("Can I get my money back for order 2?", "refund"),
    ("Refund my latest purchase", "refund"),
    ("What's the refund status of order 2?", "tracking"),
    ("Find headsets for less than INR 3000", "catalogue"),
    ("Recommend a laptop under $350", "catalogue"),
    ("Is my latest purchase still under warranty?", "warranty"),
    ("Check warranty coverage for order 3", "warranty"),
    ("What's the return policy?", "policy"),
    ("Could you do something about this?", "clarify"),
])
def test_intent_paraphrases(query, intent):
    assert agent.detect_intent(query) == intent


def test_context_survives_approval_and_trimmed_history(store):
    owner = agent.start(1)
    assert agent.message(owner, "Where is my latest order?")["facts"]["shipment"]["id"] == 1
    proposal = agent.message(owner, "cancel it")["proposal"]
    agent.decision(owner, proposal["id"], "approve")
    for query in ("its status now?", "What is the status of that order now?",
                  "Current status now of order 1?", "Status update?", "Where is my latest order?"):
        reply = agent.message(owner, query)
        assert reply["intent"] == "tracking"
        assert reply["facts"]["shipment"]["status"] == "cancelled"
        assert "order_details" in reply["selected_tools"]
        assert reply["evidence"] == []


@pytest.mark.parametrize("query", ["return it", "Can I send that order back?", "I'd like to return my latest purchase"])
def test_return_review_requires_approval_and_deduplicates(store, query):
    owner = agent.start(3)
    assert agent.message(owner, "Where is my latest order?")["facts"]["shipment"]["id"] == 3
    reply = agent.message(owner, query)
    assert reply["intent"] == "return"
    assert reply["facts"]["order_eligibility"]["eligible"]
    assert "order_details" in reply["selected_tools"]
    assert {doc["id"] for doc in reply["evidence"]} == {"RET-01", "RET-02"}
    proposal = reply["proposal"]
    assert proposal["order"] == 3
    with db.connect() as connection:
        assert not agent.tools.open_return(connection, 3, 3)
    result = agent.decision(owner, proposal["id"], "approve")
    assert result["category"] == "return"
    assert agent.decision(owner, proposal["id"], "approve") == result
    duplicate = agent.message(owner, "return it")
    assert duplicate["proposal"] is None and "already open" in duplicate["answer"]
    assert agent.message(owner, "its status now?")["facts"]["shipment"]["status"] == "delivered"


def test_return_rechecks_status_and_account(store):
    owner = agent.start(3)
    proposal = agent.message(owner, "Return order 3")["proposal"]
    with db.connect(True) as connection:
        connection.execute("UPDATE orders SET status='returned' WHERE id=3")
    assert agent.decision(owner, proposal["id"], "approve")["status"] == "blocked"
    reply = agent.message(agent.start(1), "Return order 3")
    assert "unavailable" in reply["answer"].lower()
    assert reply["proposal"] is None


def test_product_focus_and_order_focus(store):
    owner = agent.start(1)
    agent.message(owner, "Track order #1")
    products = agent.message(owner, "Find headphones under INR 8000")["facts"]["products"]
    assert len(products) > 1
    assert agent.message(owner, "How much does it cost?")["answer"].startswith("Which product")
    reply = agent.message(owner, "Tell me more about the first one")
    assert reply["facts"]["product"]["id"] == products[0]["id"]
    assert agent.message(owner, "Return it")["proposal"] is None
    assert agent.message(owner, "Status of that order?")["facts"]["shipment"]["id"] == 1
    assert agent.message(owner, "Price of the previous product?")["facts"]["product"]["id"] == products[0]["id"]


def test_structured_routing_and_invalid_response(store, monkeypatch):
    owner = agent.start(1)
    agent.message(owner, "Track order 1")
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setattr(agent, "request_order_lookup", lambda order: order == 1)

    def provider(messages, *, response_format):
        assert response_format["json_schema"]["strict"]
        assert '"active_entity_type": "order"' in messages[-1]["content"]
        return {"choices": [{"message": {"content": '{"intent":"tracking"}'}}]}, "test"

    monkeypatch.setattr(llm, "provider_request", provider)
    reply = agent.message(owner, "Any movement on the parcel?")
    assert "classify_with_groq" in reply["trace"]
    assert reply["facts"]["shipment"]["id"] == 1
    monkeypatch.setattr(llm, "provider_request", lambda *a, **kw: (
        {"choices": [{"message": {"content": '{"intent":"cancel"}'}}]}, "test"))
    reply = agent.message(owner, "Do something with it")
    assert reply["intent"] == "clarify"
    assert not reply["evidence"]


def test_router_provider_failure_clarifies(store, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")

    def unavailable(*args):
        raise httpx.ConnectError("provider unavailable")

    monkeypatch.setattr(agent, "classify_read_intent", unavailable)
    reply = agent.message(agent.start(1), "Any ideas?")
    assert reply["intent"] == "clarify"
    assert not reply["evidence"]
