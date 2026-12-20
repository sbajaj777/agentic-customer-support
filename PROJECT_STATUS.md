# Project status

Python 3.12.4 is available. The isolated project and virtual environment are on C:, with about 319 GiB free at inspection. D: had about 3 GiB free. No provider credentials were detected in the process environment. The configured Git identity is AI Assistant <ai@example.com> and has not been confirmed as the intended identity.

The dataset and 36 policy sections are implemented. The database contains 20,000 orders, 40,101 line items, 20,000 payments, 17,257 shipments, 2,000 refunds and 5,000 historical tickets. EDA found zero foreign-key errors and zero payment total mismatches.

The local LangGraph, FastAPI and Streamlit workflow is implemented. A browser smoke test created a session and tracked an order through the localhost API. The actual portal screenshot is in docs/portal.png. The final test run passed 12 tests, including the real semantic integration test. The live provider test was skipped. The tests cover authorization, approval and modification, PDF ingestion, mocked API generation, and portal integration.

The credential-free benchmark uses 360 labelled cases. The full BM25 run measured 179/180 first-place hits on held-out information cases. The extractive agent matched both expected phrase and citation on 156/180 cases. All 24 held-out workflow cases matched the expected intent, approval requirement and outcome.

The approved CPU semantic dependencies and model weights are installed. The real embedding, reranking and FAISS reload test passed. On 180 held-out policy queries, hybrid retrieval achieved 1.000 MRR, dense achieved 0.947, BM25 achieved 0.994, and hybrid with the cross-encoder achieved 0.800. The live provider comparison requires a configured credential or a local Ollama model. Public hosting has not been enabled. Docker Compose is prepared for local use and has not been executed here.

The demo uses deterministic intent routing, SQLite session snapshots, and a synthetic account selector. Real customer use requires identity integration. The template-heavy benchmark and identifier-level citation checks limit what the quality results establish. The human review worksheet awaits independent ratings.

## Follow-up

- Groq `openai/gpt-oss-20b` is configured locally through Git-ignored `.env`. The live generation and native tool workflow tests both passed. The 18-topic live panel is complete. Base LLM, Standard RAG, and Agentic RAG matched 4, 17, and 17 expected phrases and returned 0, 15, and 18 expected citations respectively. The agent displayed 14 live completions and four extractive fallbacks. See the [live report](results/followup/LIVE_REPORT.md).
- The development-only reranking study and frozen regression run are in [the follow-up report](results/followup/REPORT.md). The 24 original routing misses were resolved on the existing held-out benchmark, and all 24 transaction runs passed. Heading-aware reranking recovered most of the ranking loss. The blended ranker matched hybrid quality at higher latency.
- API sessions now isolate synthetic records by visitor, including visitors who select the same customer. The Compose file keeps the API internal, and both containers are configured as non-root. See [deployment security](docs/deployment-security.md) for target-host checks still required before any publication request.
- The public GitHub repository is on `main`. GitHub linked the first commit to Shivam Bajaj's `sbajaj777` account. The Streamlit cloud entry point passed its local smoke test, and the hosted release awaits the account deployment step. [Public repository](https://github.com/sbajaj777/agentic-customer-support)

