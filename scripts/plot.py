"""Render standalone benchmark charts with the optional matplotlib package."""

import argparse
import json
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

RESULTS = Path(__file__).resolve().parents[1] / "results"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args()
    report = json.loads((args.results / "summary.json").read_text(encoding="utf-8"))
    methods = report["retrieval"]
    labels = {"bm25": "BM25", "dense": "Dense", "hybrid": "Hybrid", "rerank": "Body rerank",
              "rerank_heading": "Heading rerank", "rerank_blend": "Blended rerank"}
    figure = Figure(figsize=(10, 4.2), layout="constrained")
    FigureCanvasAgg(figure)
    quality, timing = figure.subplots(1, 2)
    x = list(range(len(methods)))
    for offset, key, title, color in (
        (-0.19, "recall_at_k", "Recall", "#096B72"),
        (0, "mrr", "MRR", "#245B99"),
        (0.19, "ndcg_at_k", "nDCG", "#E9AB44"),
    ):
        quality.bar([i + offset for i in x], [r[key] for r in methods.values()], width=0.18, label=title, color=color)
    ticks = [labels[key] for key in methods]
    quality.set_xticks(x, ticks, rotation=15)
    quality.set_ylim(0, 1.15)
    quality.set_title("Ranking quality")
    quality.legend(loc="lower left")
    bars = timing.bar(x, [r["mean_ms"] for r in methods.values()], color="#245B99")
    timing.set_xticks(x, ticks, rotation=15)
    timing.set_title("Mean retrieval latency")
    timing.set_ylabel("Milliseconds")
    timing.bar_label(bars, fmt="%.2f", padding=2)
    timing.margins(y=0.15)
    for axis in (quality, timing):
        axis.spines[["top", "right"]].set_visible(False)
    figure.suptitle("Northline Market held-out policy retrieval", fontsize=14, fontweight="bold")
    figure.savefig(args.results / "retrieval.png", dpi=150)
    live_path = args.results / "live-summary.json"
    if live_path.exists():
        live = json.loads(live_path.read_text(encoding="utf-8"))["variants"]
        if live:
            chart = Figure(figsize=(8, 4), layout="constrained")
            FigureCanvasAgg(chart)
            axis = chart.subplots()
            variants = ["base", "rag", "agent"]
            indexes = list(range(len(variants)))
            axis.bar([i - 0.17 for i in indexes], [live[v]["assertion_match"] for v in variants], 0.32, label="Assertion phrase")
            axis.bar([i + 0.17 for i in indexes], [live[v]["expected_citation_present"] for v in variants], 0.32, label="Expected citation")
            axis.set_xticks(indexes, ["Base LLM", "Standard RAG", "Agentic RAG"])
            axis.set_ylim(0, 1.15)
            axis.set_title(f"Live held-out comparison • {live['base']['cases']} paired cases")
            axis.legend(loc="upper center")
            chart.savefig(args.results / "live-comparison.png", dpi=150)


if __name__ == "__main__":
    main()

