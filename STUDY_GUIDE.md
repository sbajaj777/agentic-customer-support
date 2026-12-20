# Northline Market Support study guide

Northline Market is a synthetic e-commerce support demo. It combines conversational routing, policy retrieval, scoped database tools and human approval. The central design decision is to separate what the user asks for, what the system verifies and what a confirmed transaction may change.

[Public demo](https://agentic-customer-support-z5ww3hz9e2gdus7v9ksojf.streamlit.app/) · [GitHub repository](https://github.com/sbajaj777/agentic-customer-support) · [Setup commands](README.md)

## Architecture and repository map

| Location | Responsibility |
|---|---|
| [app.py](app.py), [cloud_app.py](cloud_app.py) | Streamlit support chat, orders, catalogue, tickets and evaluation. `api()` sends requests. `embedded_request()` uses an in-process HTTPX ASGI transport. The cloud entry point configures demo mode and reads the owner's Streamlit Secrets. |
| [support/api.py](support/api.py) | FastAPI endpoints and Pydantic request and response models. `start()`, `send()`, `history()` and `decide()` are the chat and approval boundary. |
| [support/agent.py](support/agent.py) | LangGraph workflow, routing, contextual resolution, reply assembly, session persistence and approval. |
| [support/tools.py](support/tools.py), [support/catalogue_query.py](support/catalogue_query.py) | Customer-scoped order queries, product lookups, parsed catalogue filters, eligibility rules and approved writes. |
| [support/db.py](support/db.py), [support/sandbox.py](support/sandbox.py) | SQLite schema and transaction management. The sandbox gives each hosted visitor a private data copy and lifetime. |
| [support/policies.md](support/policies.md), [support/retrieval.py](support/retrieval.py) | Versioned policy corpus, ingestion, sparse and dense retrieval, rank fusion and experimental reranking. |
| [support/llm.py](support/llm.py), [support/variants.py](support/variants.py) | Provider requests, structured classification, native tool validation, cited answer generation and the three evaluation variants. |
| [scripts/seed.py](scripts/seed.py), [scripts/analyze.py](scripts/analyze.py), [scripts/index.py](scripts/index.py) | Seed the database, compute data-quality statistics and prepare the retrieval index. |
| [scripts/evaluate.py](scripts/evaluate.py), [scripts/compare_reranking.py](scripts/compare_reranking.py), [scripts/plot.py](scripts/plot.py), [scripts/report_live.py](scripts/report_live.py) | Generate benchmark cases, score retrieval and workflows, run paired live experiments and render reports. |
| [tests/](tests/), [results/](results/), [docs/](docs/) | Regression and optional integration tests, measured artifacts and deployment documentation. |
| [Dockerfile](Dockerfile), [compose.yaml](compose.yaml), [requirements.txt](requirements.txt), [requirements-semantic.txt](requirements-semantic.txt) | Container and dependency configuration. CPU semantic dependencies are optional. |

```mermaid
flowchart LR
    UI[Streamlit] --> API[FastAPI]
    API --> G[LangGraph]
    G --> R[Policy retrieval]
    G --> T[Scoped read tools]
    G --> L[Optional Groq]
    T --> DB[(Visitor SQLite)]
    API --> A[Proposal decision]
    A --> DB
```

Locally, the portal can call a separate FastAPI process over loopback. On Community Cloud, `cloud_app.py` runs the portal with embedded FastAPI and BM25. The browser talks to Streamlit over HTTPS and the hosted FastAPI instance has no separate public listener. The Compose files describe a separate container setup with an internal API service, non-root users and a loopback-bound portal. The Docker configuration has not been verified end to end in this workspace.

### Data model and storage

[The SQLite schema](support/db.py) links customers to orders, orders to line items and products, and orders to payments, shipments, optional refunds and tickets. The session table stores the synthetic customer ID, serialized chat history, last resolved order and pending proposal. The audit table records proposal ID, session, decision and outcome.

[`seed()`](scripts/seed.py) uses RNG seed 42 and a fixed demo date of June 1, 2026. The dataset contains 5,000 synthetic customers, 20,000 orders, 1,000 products and a handbook with 36 sections. Product prices and refund amounts use integer cents. The fixed date keeps eligibility examples repeatable. [Data audit](results/eda.json)

[`sandbox.start()`](support/sandbox.py) seeds a process-local SQLite template, copies it into a named in-memory database and returns a random bearer token. `sandbox.visitor()` resolves that token, leases the database and serializes requests for that visitor. A context variable tells `db.connect()` which store to open. Two visitors selecting the same fictional customer get separate histories and separate order state. The defaults allow 32 active visitors and a 30-minute session lifetime. A worker restart discards hosted session state.

## Request execution

1. **Start a session.** Streamlit posts the demo customer ID to `POST /sessions` and stores the returned token in Streamlit session state. Protected routes call [`bearer()` and `visitor_scope()`](support/api.py) before reading conversation or database state.
2. **Validate and route.** [`message()`](support/agent.py) rejects a new turn while a proposal is pending and invokes a bounded, acyclic graph. `validate()` blocks common instruction overrides and likely payment-card numbers. `detect_intent()` handles recognized actions, order status, catalogue requests and explicit policy language. `classify()` resolves entity references. Ambiguous messages can reach [`classify_read_intent()`](support/llm.py), which requests a strict JSON schema with a fixed set of read-only intent labels. If classification fails or yields no supported intent, the agent asks for clarification.
3. **Retrieve evidence or call tools.** `policy()` searches policy questions, loads known section IDs for action eligibility and leaves evidence empty for ordinary tracking or product details. For applicable order requests with Groq enabled, `provider_order_lookup()` first checks the order in the customer's scope and then validates the provider's native tool call against the resolved order ID. The model receives a synthetic order ID and cannot select a different one. `perform()` independently reads current data and checks business rules.
4. **Reply and persist.** Tracking, product details and action eligibility are rendered from verified facts. For policy questions, `complete()` can draft a response using retrieved passages. The agent normalizes citation typography, checks that cited IDs are present in the evidence and screens for common unsupported action claims. It falls back to retrieved text when the draft fails these checks or generation is unavailable. `review()` marks a proposal as awaiting approval. `message()` persists history, the resolved order and any pending proposal, checking that another request has not changed the session snapshot.
5. **Resolve a proposal in a separate request.** `POST /proposals/{identifier}` calls [`decision()`](support/agent.py). It matches the proposal to the session, rechecks eligibility and calls [`execute()`](support/tools.py) only on approval. The business write, audit entry and session update share a transaction. Rejection leaves the business record unchanged. Address revision produces a fresh proposal ID and requires another confirmation.

### Conversation memory and action rules

[`context_from()`, `classify()` and `message()`](support/agent.py) carry the active entity type, catalogue filters, candidate product IDs and selected product ID forward in assistant history. `last_order` is stored separately. The context survives history trimming because each response carries a snapshot. An explicit order number addresses that order, “that order” can reuse the last resolved order, and “my latest order” calls the scoped order list again. An ordinal reference such as “the first one” selects from the latest product candidates. A singular product reference with several candidates can trigger a clarification.

An approval updates the order focus in the same transaction as its outcome. A later “its status now?” resolves the order again and reads its new status from SQLite. After a product search, a generic “it” does not silently target an old order for a transaction.

| Action or read | Important implementation details |
|---|---|
| Order lookup and tracking | [`orders()` and `order_details()`](support/tools.py) use the session customer in parameterized queries. The order tool joins payment and optional shipment and refund data. |
| Catalogue search | [`catalogue_filters()` and `catalogue_budget()`](support/catalogue_query.py) parse product types and price limits. [`catalogue()`](support/tools.py) filters terms and budgets before returning results. INR uses a fixed demo conversion of ₹85 per US dollar. |
| Cancellation and address changes | [`check()`](support/tools.py) requires processing status. Cancellation changes status and voids a captured simulated payment. Address changes require a complete revised address. |
| Refunds and warranty | `check()` verifies refund eligibility using delivery date, status, payment and existing refund state. `execute()` rechecks the captured amount. `warranty()` uses delivery age and the maximum warranty duration on purchased items. |
| Returns and support tickets | A return checks the delivery window and status. An approved proposal opens a return review ticket. Item condition and policy exclusions still require review. `open_return()` prevents duplicate open requests. Approved replacement, escalation and general ticket requests also open simulated tickets. |
| Idempotency and atomicity | [`decision()`](support/agent.py) replays a recorded same-session decision outcome for an identical retry and rejects conflicting decisions. [`connect(mutate=True)`](support/db.py) starts `BEGIN IMMEDIATE`, commits on success and rolls back on error. A unique refund order ID provides an additional database constraint. |

## Retrieval and model algorithms

| Algorithm or boundary | Implementation and reason |
|---|---|
| Policy ingestion | [`load()`](support/retrieval.py) handles Markdown, text and PDF text extraction, splits headings into sections, chunks with overlap, preserves ID, title, version and effective date, and deduplicates exact chunk text by hash. `Retriever.__init__()` filters future-effective material against the fixed demo date. |
| Sparse retrieval | `tokens()` extracts lowercase alphanumeric tokens. `BM25Okapi` applies term frequency, inverse document frequency and length normalization to section headings and text. It is the hosted default and has no embedding or provider requirement. |
| Dense retrieval | `initialize_dense()` encodes heading and body with CPU `all-MiniLM-L6-v2`. `dense_ranking()` searches a FAISS `IndexFlatIP` over normalized vectors, so inner-product ranking equals cosine-similarity ranking. Embeddings and metadata are cached on disk. Unchanged index metadata enables reload. |
| Hybrid retrieval | `search()` fuses sparse and dense rankings by adding `1 / (60 + rank)` from each list. Reciprocal rank fusion combines rank order without calibrating the two score scales. |
| Cross-encoder reranking | `reranked()` scores query–passage pairs from the hybrid shortlist with `ms-marco-MiniLM-L-6-v2`. Modes compare passage body, heading plus body, and a blend of hybrid and cross-encoder ranks. The blend adds `0.25 / cross_encoder_rank` to `1 / hybrid_rank`. |
| Scoped evidence | `configured_search()` applies retrieval settings and can restrict results to a single policy family identified in the query. `search()` filters candidates and deduplicates by source and section ID. `policy()` on the retriever fetches known sections directly. |
| LLM boundary | [`provider_request()`](support/llm.py) calls the configured provider. `classify_read_intent()` returns a validated routing label. `request_order_lookup()` checks the expected tool name, exact argument shape and resolved ID. The model has no database write interface. The hosted process limits provider calls to eight per minute and 75 per rolling day. |

## Evaluation and measured results

[`cases()`](scripts/evaluate.py) generates 360 labelled cases. There are 324 policy questions, split into 144 development and 180 held-out questions, and 36 workflow decision runs, split into 12 development and 24 held-out runs. Policy templates are split by phrasing with shared policy topics. Workflow cases vary approval, rejection and leaving proposals unconfirmed. `run_task()` checks intent, whether approval was required and actual before-and-after database state using isolated seeded stores.

With one labelled relevant section per policy question, **Recall@K** measures how often it appears in the first K results and **Precision@K** is Recall@K divided by K. **MRR** averages the reciprocal of the first correct rank, using zero for misses. **nDCG@K** discounts lower-ranked hits logarithmically and divides by the ideal ranking score. [`rank_metrics()`](scripts/evaluate.py) also records mean retrieval latency. These metrics describe ranking, separate from what an answer says.

The original extractive benchmark matched both the expected phrase and citation in **156/180** policy cases. The 24 misses were routed away from policy lookup. The recorded development follow-up broadened explicit policy routing and achieved **180/180** on the reused held-out split. The archived benchmark also passed **24/24** workflow decision runs. These are regression measurements on the existing benchmark, and the reports predate the latest conversational routing patch. [Follow-up evaluation](results/followup/REPORT.md)

A fresh credential-free run on the current code also matched both the expected phrase and citation in **180/180** policy cases and passed intent, approval and database outcome checks in **24/24** workflow cases. The standalone BM25 retrieval check ranked the expected section first in **179/180** cases at its development-selected K of 1. That raw ranking check and the extractive agent's routed evidence lookup are separate measurements.

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate --full --output data/study-guide-offline
```

| Archived retrieval run at K=5 | Held-out MRR | Held-out nDCG | Mean latency |
|---|---:|---:|---:|
| BM25 | 0.997 | 0.998 | 0.16 ms |
| Dense | 0.949 | 0.962 | 13.05 ms |
| Hybrid | 1.000 | 1.000 | 12.62 ms |
| Cross-encoder, body only | 0.800 | 0.850 | 105.10 ms |
| Cross-encoder, heading and body | 0.981 | 0.986 | 115.78 ms |
| Hybrid and cross-encoder blend | 1.000 | 1.000 | 118.56 ms |

All six modes reached 100% recall at five in this archived comparison. Body-only reranking placed the correct section lower. Adding headings recovered most of the loss, while the blend matched hybrid's rank quality with higher measured latency. For this small corpus, the hosted default prioritizes BM25's low latency. [Retrieval chart](results/followup/retrieval.png)

[`variants.answer()`](support/variants.py) calls the model with the question for Base LLM, adds policy evidence for Standard RAG, and runs the LangGraph path for Agentic RAG. The completed live panel has **18 paired synthetic policy questions** with Groq GPT-OSS 20B, a shared temperature and token budget. `live_run()` journals results, resumes compatible configurations and stops on HTTP 429. `score_answer()` matches a normalized expected phrase and checks for the expected citation ID.

| Live variant | Expected phrase | Expected citation | Mean latency | Mean total tokens |
|---|---:|---:|---:|---:|
| Base LLM | 4/18 | 0/18 | 1.74 s | 500 |
| Standard RAG | 17/18 | 15/18 | 1.35 s | 867 |
| Agentic RAG | 17/18 | 18/18 | 1.34 s | 862 |

The final live report reused Base LLM and Standard RAG outputs after a citation-format fix, then reran Agentic RAG. Agentic RAG displayed 14 live answers and four extractive fallbacks. The first run exposed Unicode citation formatting rejected by the original gate. Normalization corrected that interoperability issue. Phrase matching can penalize equivalent wording, and ID presence does not establish claim-level faithfulness. [Live report](results/followup/LIVE_REPORT.md) · [Live chart](results/followup/live-comparison.png) · [Raw results](results/followup/live.jsonl)

## Verified scope and pending work

| Status | Evidence or boundary |
|---|---|
| Implemented and locally tested | The latest routing release passed 46 regular tests. Coverage includes routing paraphrases, context after approval, scoped access, session expiration, approval retries, catalogue budgets, provider outage handling and return revalidation. [System tests](tests/test_system.py) · [Context regressions](tests/test_context_routing.py) |
| Hosted and verified | Browser checks confirmed cancellation follow-up status, catalogue and product context, independent visitor state, and return approval with duplicate prevention on synthetic records. |
| Optional integrations exercised | The CPU embedding, reranking and index-reload integration passed in an earlier semantic run. Two live tests on Groq GPT-OSS 120B passed for generation, native tool invocation, structured classification and approval during the latest routing release. [Optional tests](tests/test_optional_integration.py) |
| Hosted live classifier retest pending | A live native order tool invocation succeeded during deployment verification. The final hosted GPT-OSS 20B classifier check used the clarification fallback while Groq was rate-limiting the configured model. The two reported workflows passed on the final hosted release using the local tools. |
| Broader evaluation pending | The full 180-question live comparison and independent human review are unfinished. The completed 18-question live panel measures policy answers. The separate workflow benchmark and regression tests establish tool and transaction behavior on their own cases. [Human review worksheet](results/followup/human-review.csv) |
| Production boundaries | The hosted demo uses fictional data, a customer selector and process-local sessions, storage and rate limits. Real deployment would require verified identity, durable shared state, operations controls and stronger claim-level verification. The regex and structured classifier cover supported intent families, with ambiguity and paraphrase limits. |

Keep local credentials in the Git-ignored `.env` or environment variables, and hosted credentials in owner-only Streamlit Secrets. [The example environment file](.env.example) is a template. Generated stores and model weights belong under ignored `data/`. Earlier [project status notes](PROJECT_STATUS.md) describe prior milestones, including setup steps that preceded the current public deployment.

## Technical interview questions and answers

1. **What makes the agent different from Standard RAG?** Standard RAG retrieves passages and generates an answer for the query. The agent conditionally chooses policy lookup, product or account tools, or a transaction proposal. Approval executes through a separate API request. See [`variants.answer()`](support/variants.py) and [the graph](support/agent.py).
2. **How does “its status now?” work after cancellation?** The approval transaction preserves the last order and active order context. The next turn resolves the reference and calls the scoped order tool against current data. The prior assistant answer is never used as the source of order status. See [`decision()`, `classify()` and `perform()`](support/agent.py).
3. **Why use rules and an LLM together?** Rules give reliable routes for recognized requests and keep business checks auditable. The structured classifier can interpret ambiguous wording and emits only an allowlisted read intent. Uncertainty leads to clarification. See [`detect_intent()`](support/agent.py) and [`classify_read_intent()`](support/llm.py).
4. **How is model tool calling constrained?** The app resolves and authorizes the order first, then validates the model's proposed tool name and matching integer ID. Execution uses the session-scoped database read. Approval and mutation remain application operations. See [`provider_order_lookup()`](support/agent.py) and [`request_order_lookup()`](support/llm.py).
5. **What happens if an approval is submitted twice?** The audit record is keyed by proposal ID and checked against the session. An identical retry replays the outcome. The original state change and audit insert were committed atomically. See [`decision()`](support/agent.py) and [`connect()`](support/db.py).
6. **How do two visitors selecting Customer 1 stay isolated?** Each token resolves to a separately copied database. Order queries still check customer ownership inside that database. See [`sandbox.start()` and `visitor()`](support/sandbox.py) and [`order_details()`](support/tools.py).
7. **Why did reranking reduce MRR even with the same recall?** Correct sections remained in the top five but moved down. The body-only cross-encoder lost heading context. The heading and blend experiments show how much ranking recovered and what the extra latency cost. See the [reranking study](results/followup/REPORT.md).
8. **What does 18/18 expected citations prove?** The displayed Agentic RAG answers contained the expected section ID in this small synthetic panel. Four responses used extractive fallback. The metric does not check every factual claim or establish production accuracy. See [`score_answer()`](scripts/evaluate.py) and the [live report](results/followup/LIVE_REPORT.md).
9. **How did you test transactional correctness?** Workflow tests compare database snapshots before the proposal and after approval, rejection or leaving it pending. The regression suite checks revalidation after a record changes, duplicate prevention and cross-session rejection. See [`run_task()`](scripts/evaluate.py) and [`test_context_routing.py`](tests/test_context_routing.py).
10. **What would you change before using it for real customers?** Replace the demo selector with verified identities, use durable session and audit storage, add reviewed authorization and operational controls, and evaluate with more varied questions plus independent claim-level review. The current scope is documented in [deployment security](docs/deployment-security.md).
