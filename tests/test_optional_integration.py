import os

import pytest

from scripts.seed import seed
from support import agent, db, retrieval
from support.llm import complete


@pytest.mark.skipif(os.getenv("TEST_SEMANTIC") != "1", reason="requires cached CPU model checkpoints")
def test_real_embeddings_reranking_and_index_reload(tmp_path, monkeypatch):
    monkeypatch.setattr(retrieval, "DATA", tmp_path)
    monkeypatch.setenv("HF_HOME", str(db.DATA / "models"))
    first = retrieval.Retriever(semantic=True)
    query = "How many days before my refund appears?"
    assert first.index.ntotal == len(first.docs)
    for mode in ("dense", "hybrid", "rerank"):
        assert "REF-02" in {doc["id"] for doc in first.search(query, mode=mode, k=5)}
    saved = tmp_path / "policies.faiss"
    before = saved.stat().st_mtime_ns
    second = retrieval.Retriever(semantic=True)
    assert saved.stat().st_mtime_ns == before
    assert first.search(query, mode="dense") == second.search(query, mode="dense")


@pytest.mark.skipif(os.getenv("TEST_LIVE_LLM") != "1", reason="requires explicit opt-in and a configured provider")
def test_live_provider_roundtrip():
    reply = complete("Which policy describes cancelled orders?", [{"id": "CAN-01", "text": "Cancel processing orders only."}])
    assert reply["answer"].strip()


@pytest.mark.skipif(os.getenv("TEST_LIVE_LLM") != "1", reason="requires explicit opt-in and Groq credentials")
def test_real_groq_tool_and_approval(tmp_path, monkeypatch):
    if os.getenv("LLM_PROVIDER") != "groq":
        pytest.skip("native tool verification is configured for Groq")
    monkeypatch.setattr(db, "DATA", tmp_path)
    seed()
    owner, visitor = agent.start(1), agent.start(2)
    tracking = agent.message(owner, "Track order #1", require_live=True)
    assert "provider_tool_validated" in tracking["trace"]
    proposal = agent.message(owner, "Cancel it", require_live=True)
    assert "provider_tool_validated" in proposal["trace"] and "await_approval" in proposal["trace"]
    assert proposal["proposal"]["order"] == 1
    identifier = proposal["proposal"]["id"]
    with db.connect() as connection:
        assert db.one(connection, "SELECT status FROM orders WHERE id=1")["status"] == "processing"
    with pytest.raises(agent.Conflict):
        agent.decision(visitor, identifier, "approve")
    foreign = agent.message(visitor, "Track order #1", require_live=True)
    assert "provider_tool_skipped_unavailable_order" in foreign["trace"] and "unavailable" in foreign["answer"].lower()
    assert agent.decision(owner, identifier, "approve")["status"] == "cancelled"
    reply = agent.message(owner, "Any movement on the parcel?", require_live=True)
    assert "classify_with_groq" in reply["trace"]
    assert "provider_tool_validated" in reply["trace"]
    assert reply["facts"]["shipment"]["status"] == "cancelled"
    assert agent.decision(owner, identifier, "approve")["status"] == "cancelled"
    with db.connect() as connection:
        assert db.one(connection, "SELECT COUNT(*) AS count FROM audit WHERE id=?", identifier)["count"] == 1

