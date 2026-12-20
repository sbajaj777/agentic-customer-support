"""Compare frozen reranking candidates on the existing development split."""

import json
from collections import Counter

from scripts.evaluate import cases, rank_metrics
from support.agent import detect_intent
from support.db import ROOT
from support.retrieval import Retriever


def main():
    development = [case for case in cases() if case["split"] == "dev" and case["difficulty"] == "information"]
    retriever = Retriever(semantic=True)
    metrics = {mode: rank_metrics(retriever, development, mode, 5)
               for mode in ("hybrid", "rerank", "rerank_heading", "rerank_blend")}
    routing = Counter(detect_intent(case["query"]) for case in development)
    report = {"cases": len(development), "routing": dict(routing), "retrieval_at_5": metrics}
    (ROOT / "results" / "followup-development.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
