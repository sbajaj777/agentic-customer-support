# Follow-up evaluation

The original held-out run had 24 policy questions routed to order or catalogue workflows. The old router required certain sentence openings before giving policy language priority. The new rule gives explicit policy vocabulary priority over transactional keywords. On the 144 development questions the revised router chose the policy workflow every time. The frozen follow-up matched both the expected phrase and citation on all 180 held-out policy questions, compared with 156 in the original extractive run. All 24 held-out transactional runs still passed.

| Retrieval method at K=5 | Development MRR | Held-out MRR | Held-out nDCG | Held-out mean latency |
|---|---:|---:|---:|---:|
| Dense | — | 0.949 | 0.962 | 13.05 ms |
| BM25 | — | 0.997 | 0.998 | 0.16 ms |
| Hybrid | 1.000 | 1.000 | 1.000 | 12.62 ms |
| Body-only cross-encoder | 0.788 | 0.800 | 0.850 | 105.10 ms |
| Heading and body cross-encoder | 0.986 | 0.981 | 0.986 | 115.78 ms |
| Heading and body cross-encoder blended with hybrid ranks | 1.000 | 1.000 | 1.000 | 118.56 ms |

All held-out modes reached 100% recall at five. Body-only reranking recovered the relevant section but moved it lower in the list, and it discarded section titles used by the other rankers. Restoring titles recovered most of the MRR loss. Blending used the predetermined development rule `1 / hybrid_rank + 0.25 / cross_encoder_rank`. It matched hybrid's rank quality on this benchmark and took substantially longer. Hybrid is the quality choice for this corpus. BM25 remains the low-latency default.

The routing and reranking follow-up used the existing development subset. The follow-up reused a previously measured held-out split, so these measurements are regression evidence on the benchmark. The questions use templates and one labelled policy per question.

[Development report](../followup-development.json) · [Held-out results](summary.json) · [Retrieval chart](retrieval.png) · [Information traces](information-traces.jsonl) · [Workflow traces](traces.jsonl)

The first live run exposed a citation interoperability issue. Groq used Unicode citation brackets and hyphens, so the agent's ASCII-only gate fell back to extractive text on all 18 cases. The revised gate canonicalizes citation formatting and still checks each identifier against retrieved evidence. The first run remains archived. The revised comparison preserves the raw Base LLM and Standard RAG responses and records their reuse, while rerunning Agentic RAG. The final scoring normalizes citation typography and whitespace across all three systems.

Two reviewed misses illustrate the scoring limits. For REF-02, the Base LLM gave a five-business-day refund deadline, while the retrieved policy says five to ten business days. For PAY-01, Standard RAG advised confirming that sufficient funds are available. It preserved the policy meaning but missed the contiguous expected phrase “available funds.” The [live report](LIVE_REPORT.md), [comparison chart](live-comparison.png), and [live journal](live.jsonl) contain the measured results and underlying responses.
