import asyncio
import logging
import os

import httpx
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Northline Market Support", page_icon="◈", layout="wide")
st.markdown("""
<style>
.stApp {background: #f3f6fa}
[data-testid="stSidebar"] {background: #e5eef8}
.hero {background:#122d4b;border-radius:18px;padding:26px 30px;color:white;margin-bottom:24px}
.hero h1 {color:white;margin:0;padding:0}
.hero p {margin:0 0 4px;color:#9de4da;font-weight:600}
</style>
""", unsafe_allow_html=True)
st.markdown('<div class="hero"><p>NORTHLINE MARKET</p><h1>Customer support</h1></div>', unsafe_allow_html=True)
BASE = os.getenv("SUPPORT_API", "http://127.0.0.1:8000")


@st.cache_resource
def seed_embedded_store():
    from scripts.seed import seed

    seed()
    return True


async def embedded_request(method, path, headers, **kwargs):
    from support.api import app

    seed_embedded_store()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://embedded") as client:
        return await client.request(method, path, headers=headers, **kwargs)


def api(method, path, **kwargs):
    token = st.session_state.get("token", "")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    if os.getenv("SUPPORT_EMBEDDED") == "1":
        response = asyncio.run(embedded_request(method, path, headers, **kwargs))
    else:
        response = httpx.request(method, BASE + path, headers=headers, timeout=25, **kwargs)
    response.raise_for_status()
    return response.json()


try:
    customer = st.sidebar.selectbox("Demo customer", [1, 2, 3, 4, 5], format_func=lambda i: f"Customer {i}")
    if st.session_state.get("customer") != customer:
        st.session_state.token = api("POST", "/sessions", json={"customer": customer})["token"]
        st.session_state.customer = customer
    support, orders, products, tickets, evaluation = st.tabs(["Support", "Orders", "Catalogue", "Tickets", "Evaluation"])
    with support:
        chat, inspection = st.columns([2, 1], gap="large")
        try:
            state = api("GET", "/history")
        except httpx.HTTPStatusError as error:
            if error.response.status_code != 404:
                raise
            st.session_state.pop("token", None)
            st.session_state.pop("customer", None)
            st.rerun()
        pending = state["pending"]
        with chat:
            query = None
            examples = ["Where is my latest order?", "What is the refund policy?", f"Track order #{customer}"]
            for column, example in zip(st.columns(3), examples):
                if column.button(example, disabled=bool(pending)):
                    query = example
            for entry in state["history"]:
                with st.chat_message(entry["role"]):
                    st.text(entry["answer"])
            if pending:
                st.info("Review the proposal above before confirming.")
                approve, reject = st.columns(2)
                choice = "approve" if approve.button("Confirm", type="primary") else "reject" if reject.button("Reject") else None
                address = None
                if pending["action"] == "address":
                    address = st.text_input("Revised shipping address")
                    if st.button("Revise proposal", disabled=len(address) < 8):
                        choice = "modify"
                if choice:
                    api("POST", f"/proposals/{pending['id']}", json={"choice": choice, "address": address})
                    st.rerun()
            query = st.chat_input("Ask about an order, a product, or a policy", disabled=bool(pending)) or query
            if query:
                api("POST", "/messages", json={"query": query})
                st.rerun()
        with inspection:
            st.subheader("Agent activity")
            provider = api("GET", "/provider")
            if provider["configured"]:
                st.caption(f"{provider['provider'].title()} · {provider['model']} configured")
            else:
                st.caption("Local tools · live model disabled")
            last = next((e for e in reversed(state["history"]) if "trace" in e), None)
            if last:
                st.caption(f"{last['intent'].title()} · {last['latency_ms']} ms")
                if last.get("generation"):
                    st.caption(f"Answer mode · {last['generation'].replace('_', ' ')}")
                for stage in last["trace"]:
                    st.write(stage.replace("_", " ").capitalize())
                if last.get("selected_tools"):
                    st.caption("Tools used")
                    st.write(", ".join(name.replace("_", " ") for name in last["selected_tools"]))
                if pending:
                    st.caption("Confirmation pending")
                for evidence in last.get("evidence", []):
                    with st.expander(evidence["section"]):
                        st.write(evidence["text"])
                        st.caption(f"{evidence['source']} · v{evidence['version']}")
                if last.get("facts"):
                    with st.expander("Tool results"):
                        st.json(last["facts"])
    with orders:
        st.dataframe(api("GET", "/orders"), hide_index=True, use_container_width=True)
    with products:
        category = st.selectbox("Category", ["", "Audio", "Computing", "Home", "Office", "Outdoor"])
        for product in api("GET", "/products", params={"category": category}):
            st.markdown(f"**{product['name']}** · #{product['id']} · ${product['cents']/100:.2f} · {product['specs']}")
    with tickets:
        st.dataframe(api("GET", "/tickets"), hide_index=True, use_container_width=True)
    with evaluation:
        report = api("GET", "/evaluation")
        if report:
            workflow = report.get("agent_workflow", {})
            if workflow:
                indicators = st.columns(4)
                indicators[0].metric("Workflow outcomes", f"{workflow['outcome_ok']:.0%}")
                indicators[1].metric("Approval checks", f"{workflow['approval_ok']:.0%}")
                indicators[2].metric("Mean response time", f"{workflow['latency_ms']:.1f} ms")
                indicators[3].metric("Workflow cases", report["transaction_cases"])
            if report.get("retrieval"):
                st.subheader("Policy retrieval")
                st.bar_chart(pd.DataFrame(report["retrieval"]).T[["recall_at_k", "mrr", "ndcg_at_k"]])
            if report.get("live"):
                st.subheader("Live information comparison")
                st.dataframe(pd.DataFrame(report["live"]).T, use_container_width=True)
            else:
                st.caption("A live comparison requires a configured model provider.")
            if report.get("extractive_information"):
                info = report["extractive_information"]
                st.caption(f"Extractive answers matched the expected phrase in {info['assertion_match']:.1%} of {info['cases']} cases.")
            if report.get("failure_categories"):
                st.subheader("Workflow failures")
                st.json(report["failure_categories"])
        else:
            st.info("Evaluation results appear here after a measured run.")
except httpx.HTTPError as error:
    logging.getLogger(__name__).warning("Support API request failed: %s", error)
    st.error("The support service could not complete this request. Check that the backend is running and healthy.")

