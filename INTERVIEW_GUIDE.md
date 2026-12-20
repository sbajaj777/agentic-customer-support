# Interview guide

| Question | Implementation and concise answer |
|---|---|
| Why RAG? | Policy deadlines and exceptions change independently of the model. Updating the handbook and refreshing the index is cheaper and easier to audit than training a model each time. |
| What are embeddings? | An encoder maps text into vectors. Related phrases may map near each other even when they use different words. The encoder in [retrieval.py](support/retrieval.py) produces normalized vectors. |
| How does cosine similarity work? | Cosine divides a dot product by vector lengths. With unit vectors, FAISS can use the inner product directly. Flat indexing scans the corpus and is appropriate for this small handbook. |
| Why chunk and overlap? | Chunking preserves section-level citations and bounds context size. Token overlap helps preserve facts near a chunk boundary. Large overlap adds retrieval duplication and storage. |
| What does BM25 provide? | BM25 weighs rare terms more strongly, saturates repeated terms and normalizes for document length. It is especially effective for exact product, policy, and procedure terminology. |
| How does hybrid retrieval work? | Reciprocal rank fusion adds inverse-rank contributions from dense and lexical rankings. This combines relevance orderings with different score units. |
| What does reranking add? | A cross-encoder reads query and passage together for the candidate set. This can improve ordering at the cost of additional CPU work. |
| LangChain versus LangGraph? | [llm.py](support/llm.py) uses LangChain to build chat messages. [agent.py](support/agent.py) uses LangGraph to run bounded state transitions for validation, routing, evidence and response assembly. |
| What makes the workflow agentic? | The user request and prior order context determine which scoped tools run. Requests may produce a proposal, while a separate decision confirms and records the operation. |
| Where are structured outputs used? | Pydantic validates order arguments, proposals and API requests. Routing is deterministic. The live model returns policy prose, and the system validates cited IDs before displaying it. |
| How does session memory work? | SQLite stores limited history, the latest verified order reference and pending proposals under an opaque session token. The graph loads a session snapshot and checks for concurrent changes before storing its result. |
| How is approval enforced? | A proposal contains the action, order, details and random ID. The decision endpoint checks the token and proposal, revalidates live state and commits the action with its audit record. |
| How do retries behave? | Replaying the same decision returns the committed result. Another session cannot use the proposal ID. A competing refund request is rechecked and blocked if a refund already exists. |
| How do you limit hallucinations and injection? | Retrieved text is supplied as evidence data, deterministic rules decide transactions, and the model has no write tools. Identifier validation catches invented IDs but cannot prove each factual claim. |
| How is authorization different from intent detection? | Intent chooses the support workflow. The database predicate binds order access to session identity, regardless of the words used in chat. |
| What do retrieval metrics mean? | Precision measures relevant hits divided by K, recall divides hits by labelled relevant sections, MRR measures reciprocal first relevant rank, and nDCG discounts relevant results deeper in the list. |
| How do you measure agent performance? | [evaluate.py](scripts/evaluate.py) measures intent, approval, and outcome checks using fresh database state per scenario. A separate information comparison controls provider and generation settings. |
| How do you handle cost and latency? | Use extractive answers locally, choose candidate depth on development data, and bound and journal paid-capable requests. Run the short smoke evaluation first. |
| What are the limitations? | Template-heavy cases do not measure generalization to real customers. The local demo selector is not real authentication. A live three-way benchmark and claim-level review require confirmed provider and reviewer access. |

## Walkthrough

Track order #1 from demo account 1, then ask “Cancel it.” The tracking tool establishes the authorized order reference. The next turn cites CAN-01 and waits for confirmation. Approving changes the order state and voids any captured simulated payment. Repeating the same approval replays the audit result.

## Résumé examples

- Built an approval-gated LangGraph support workflow that matched expected outcomes on 24 of 24 held-out synthetic workflow runs.
- Implemented a cited policy retrieval baseline with BM25 and measured 179 of 180 expected first-ranked documents on held-out policy queries.
- Generated and validated a reproducible e-commerce dataset with 20,000 orders and 40,101 line items, with zero foreign-key violations and payment reconciliation mismatches.

