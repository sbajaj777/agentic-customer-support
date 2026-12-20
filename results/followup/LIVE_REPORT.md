# Live held-out comparison

Provider **groq**, model **openai/gpt-oss-20b**. Completed **18 of 18** paired cases. Each case was submitted to all three variants with the same model, temperature and token budget.

| Variant | Cases | Expected phrase | Expected citation | Mean latency | Mean tokens |
|---|---:|---:|---:|---:|---:|
| Base LLM | 18 | 22.2% | 0.0% | 1.74 s | 500 |
| Standard RAG | 18 | 94.4% | 83.3% | 1.35 s | 867 |
| Agentic RAG | 18 | 94.4% | 100.0% | 1.34 s | 862 |

The assertion metric matches a labelled phrase after Unicode and whitespace normalization. Equivalent phrasing can score as a miss. The citation metric checks the expected section identifier and accepts the provider's Unicode bracket and dash forms. The base system received no policy passages.

- Base LLM answer paths: live=18
- Standard RAG answer paths: live=18
- Agentic RAG answer paths: live=14, live_with_extractive_fallback=4

See the per-case journal for generation paths and reused baseline provenance.

## Cases missing a phrase or citation

| Policy | Variant | Phrase matched | Expected citation present | Answer path |
|---|---|---|---|---|
| RET-01 | Base LLM | Yes | No | live |
| RET-02 | Base LLM | Yes | No | live |
| REF-02 | Base LLM | No | No | live |
| REF-03 | Base LLM | Yes | No | live |
| REF-03 | Standard RAG | Yes | No | live |
| CAN-02 | Base LLM | No | No | live |
| SHP-02 | Base LLM | No | No | live |
| SHP-03 | Base LLM | No | No | live |
| DMG-01 | Base LLM | No | No | live |
| WAR-02 | Base LLM | Yes | No | live |
| DSC-01 | Base LLM | No | No | live |
| DSC-01 | Standard RAG | Yes | No | live |
| DSC-03 | Base LLM | No | No | live |
| PAY-01 | Base LLM | No | No | live |
| PAY-01 | Standard RAG | No | Yes | live |
| PAY-01 | Agentic RAG | No | Yes | live |
| PAY-02 | Base LLM | No | No | live |
| ADR-02 | Base LLM | No | No | live |
| REP-02 | Base LLM | No | No | live |
| REP-02 | Standard RAG | Yes | No | live |
| ESC-02 | Base LLM | No | No | live |
| FAQ-03 | Base LLM | No | No | live |
| FAQ-06 | Base LLM | No | No | live |

[Measured summary](live-summary.json) · [Per-case journal](live.jsonl) · [Comparison chart](live-comparison.png)
