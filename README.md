# Northline Market Support

Northline Market is a fictional e-commerce support portal. A customer can look up an order, ask about policies, and approve simulated changes. The agent combines policy evidence with deterministic eligibility checks and a transaction ledger.

![The running portal showing an order tracking result and the agent activity panel](docs/portal.png)

## Run locally

Requires Python 3.12. Run the following from the project root in PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m scripts.seed
.\.venv\Scripts\python -m scripts.analyze
.\.venv\Scripts\python -m scripts.index
.\.venv\Scripts\python -m uvicorn support.api:app --host 127.0.0.1 --port 8000
```

Start the portal in a second terminal.

```powershell
.\.venv\Scripts\python -m streamlit run app.py --server.address 127.0.0.1
```

Open [the portal](http://127.0.0.1:8501) or [Swagger UI](http://127.0.0.1:8000/docs). With customer 1, send “Track order #1” followed by “Cancel it.” With customer 2, send “Refund order #2.” The database persists changes. Point `SUPPORT_DATA` at a new directory and seed it to get a fresh sandbox.

## Architecture

```mermaid
flowchart LR
  UI[Streamlit portal] --> API[FastAPI]
  API --> G[LangGraph]
  G --> R[Policy retriever]
  R --> K[Markdown, text, PDF]
  R --> I[BM25 and optional FAISS]
  G --> T[Scoped read tools and business rules]
  T --> DB[(SQLite)]
  G --> L[Optional LangChain provider prompt]
  API --> A[Approval transaction]
  A --> DB
```

```mermaid
flowchart LR
  START --> V[Validate input]
  V -- Blocked --> END
  V -- Accepted --> C[Classify and resolve context]
  C --> R[Retrieve policy]
  R --> P[Read tools, verify rules, draft response]
  P --> S[Return response or proposal]
  S --> END
  S -. Separate confirmation request .-> A[Recheck and execute]
  A --> H[Record audit and history atomically]
```

Validation catches common attempts to override instructions. Classification selects a scoped workflow and resolves order references. Retrieval supplies the applicable policy or routes unanswered policy questions toward human support. The read and verification node produces a response or immutable proposal. The approval endpoint rechecks ownership and eligibility and commits the operation, audit, and history together. SQLite persists conversation state outside the graph. Graph execution is bounded and has no cycles.

## Data and tools

```mermaid
erDiagram
    CUSTOMERS ||--o{ ORDERS : places
    ORDERS ||--|{ ITEMS : contains
    PRODUCTS ||--o{ ITEMS : references
    ORDERS ||--|| PAYMENTS : paid_via
    ORDERS ||--o| SHIPMENTS : ships_via
    ORDERS ||--o| REFUNDS : refunded_via
    CUSTOMERS ||--o{ TICKETS : owns
    ORDERS o|--o{ TICKETS : concerns
    CUSTOMERS ||--o{ SESSIONS : uses
    SESSIONS ||--o{ AUDIT : records
```

The generator uses seed 42, Faker names, a fixed reference date of 2026-06-01, and synthetic addresses. Payment totals come from item quantities and prices in integer cents. The policy handbook contains 36 cited sections. [EDA output](results/eda.json) records table counts, missing values, delivery delays and integrity checks.

| Capability | Implementation |
|---|---|
| Profile, orders, order details, shipping | Scoped queries using the session customer ID |
| Product search, compare | Category or name search and specification lookup by product ID |
| Policy lookup | Search or retrieve an applicable policy section by ID |
| Refund eligibility and amount | Delivery date, payment and status checks, one refund record per order |
| Cancellation and address changes | Processing status required, approval rechecks the order |
| Warranty | Date of delivery and warranty duration from purchased items |
| Ticket, escalation and replacement | Approved requests create an open simulated ticket |

## Retrieval and providers

The default BM25 configuration runs without credentials or model weights. Optional semantic retrieval uses normalized MiniLM vectors in FAISS, reciprocal rank fusion with BM25, and a MiniLM cross-encoder. Ingestion preserves titles, section IDs, versions and effective dates. Reindexing reuses embeddings for unchanged chunks.

```powershell
.\.venv\Scripts\python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python -m pip install -r requirements-semantic.txt
$env:HF_HOME = Join-Path $PWD 'data/models'
.\.venv\Scripts\python -m scripts.evaluate --semantic --full
```

Copy `.env.example` to `.env` for live generation. Set `LLM_PROVIDER=groq`, add a project key, and use the default `openai/gpt-oss-20b` if available on your Free plan. Check your account limits before evaluation. Gemini uses `GEMINI_API_KEY` and an explicitly selected available model. OpenAI and an existing Ollama installation are optional and require an explicit model name. Provider switching is manual. [Groq models](https://console.groq.com/docs/models), [Groq quotas](https://console.groq.com/docs/rate-limits), [Gemini compatibility](https://ai.google.dev/gemini-api/docs/openai), [Ollama compatibility](https://docs.ollama.com/api/openai-chat-completions).

## Evaluation

```powershell
.\.venv\Scripts\python -m pytest -q
.\.venv\Scripts\python -m scripts.evaluate --full
.\.venv\Scripts\python -m scripts.evaluate --live --max-requests 9
```

The dataset has 360 labelled cases. Policy cases use authored topics and template variations. The split holds out query templates and workflow scenarios, with shared document topics. Development runs select retrieval depth by nDCG, recall and lower depth in tie cases. Transactional cases start from separate seeded databases. The live information experiment compares the base LLM, standard RAG, and the agent using one provider configuration. A complete 180-question comparison needs up to 540 requests. The bounded runner journals individual results, resumes and stops on HTTP 429.

Read [measured results](results/summary.json), [workflow traces](results/traces.jsonl), [information traces](results/information-traces.jsonl), and the [human review worksheet](results/human-review.csv). In the credential-free run, BM25 returned the expected first document for 179 of 180 held-out policy queries. The extractive workflow matched both the expected answer phrase and citation in 156 of 180 cases. All 24 mismatches were routed away from the policy workflow. All 24 held-out workflow runs matched the expected intent, approval requirement and state outcome. These metrics describe synthetic scenarios. Phrase and citation matching are limited proxies for answer quality. The worksheet supports faithfulness and relevance review.

| Retrieval method | Selected K | Recall | MRR | nDCG |
|---|---:|---:|---:|---:|
| Dense | 3 | 99.4% | 0.947 | 0.959 |
| BM25 | 1 | 99.4% | 0.994 | 0.994 |
| Hybrid | 1 | 100% | 1.000 | 1.000 |
| Hybrid with cross-encoder | 5 | 100% | 0.800 | 0.850 |

Hybrid ranked the expected section first for all 180 policy queries. The cross-encoder recovered the expected section within five results but moved it lower on average. It also scores passage body text without the headings used in dense and sparse retrieval. The default portal uses BM25 for the fast, credential-free path. The benchmark evaluates each method at its development-selected depth, while the portal defaults to a four-section evidence window.

![Measured retrieval quality and latency by method](results/retrieval.png)

## Deployment and security

`docker compose up --build` runs both services on loopback and keeps SQLite on a named volume. The compose file includes an API health check. For hosted environments, plan for a trusted identity source, per-visitor demo isolation, durable storage, rate limiting, and sufficiently large CPU and memory allocations for the optional semantic stack. Streamlit Community Cloud has resource limits and needs a separately reachable API in this architecture. [Streamlit hosting limits](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app).

The local demo selector intentionally grants access to fictional accounts. Session tokens scope reads and pending approvals to the selected account. Queries use bound parameters. The model only drafts policy answers and has no database write interface. Citation validation checks identifier membership. Full claim verification, a real login flow, session expiry and distributed rate limiting are future work. See [project status](PROJECT_STATUS.md) for verified scope.

Use `TEST_SEMANTIC=1` to exercise the installed CPU models and index reload. Use `TEST_LIVE_LLM=1` only after configuring a provider and checking quota. The regular test run uses a mocked response for the generation boundary.

AI assistance was used to implement this project.

The [follow-up evaluation](results/followup/REPORT.md) records the development reranking study and held-out regression results. The public demo design and outstanding verification are documented in the [deployment security notes](docs/deployment-security.md).

### Streamlit Community Cloud

Select this GitHub repository, its default branch, `cloud_app.py` as the entry point, and Python 3.12. The public entry point runs FastAPI inside Streamlit with BM25 and isolated synthetic visitor data. Order and catalogue tools run with an empty Secrets panel. To enable live Groq, add the following through the owner's Streamlit Secrets settings. Use a Free-plan project key. The public process caps Groq at eight requests per minute and 75 per rolling day. When Groq is unavailable, the deterministic tools and extractive policy answers remain usable. [Streamlit deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)

```toml
[groq]
enabled = true
api_key = "YOUR_GROQ_KEY"
```

The Agent activity panel shows provider configuration and the per-turn execution path. A native tool validation or a live answer confirms that a provider request succeeded. INR catalogue budgets use a fixed demo conversion of ₹85 per US dollar.

Generate a key on a Groq Free-plan project and save it in the repository's ignored `.env` as `GROQ_API_KEY`. Set `LLM_PROVIDER=groq` and `LLM_MODEL=openai/gpt-oss-20b`. Verify the project is on the Free plan in the provider console before running live commands. The 18-topic panel takes up to 54 requests. The full 180-case comparison takes up to 540 requests and should be resumed across quota resets. [Groq API keys](https://console.groq.com/keys) · [Groq Free plan limits](https://console.groq.com/docs/rate-limits)

```powershell
$env:TEST_LIVE_LLM = '1'
.\.venv\Scripts\python -m pytest -q tests/test_optional_integration.py -k "live_provider_roundtrip or real_groq"
.\.venv\Scripts\python -m scripts.evaluate --live-only --live-cases 18 --max-requests 54 --output results/followup
python -m scripts.plot --results results/followup
.\.venv\Scripts\python -m scripts.report_live --results results/followup
```

