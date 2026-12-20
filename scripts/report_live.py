"""Build a Markdown report from the existing live journal and summary."""

import argparse
import json
from collections import Counter
from pathlib import Path

VARIANTS = {"base": "Base LLM", "rag": "Standard RAG", "agent": "Agentic RAG"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path("results/followup"))
    args = parser.parse_args()
    directory = args.results
    summary = json.loads((directory / "live-summary.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (directory / "live.jsonl").read_text(encoding="utf-8").splitlines()]
    cases = {row["id"]: row for line in (directory / "cases.jsonl").read_text(encoding="utf-8").splitlines()
             if (row := json.loads(line))}
    config = rows[-1]["config"]
    selected = {(r["id"], r["variant"]): r for r in rows if r["config"] == config}
    counts = Counter(key for key, _ in selected)
    paired = [key for key in config[-1] if counts[key] == len(VARIANTS)]
    report = [
        "# Live held-out comparison",
        "",
        f"Provider **{config[1]}**, model **{config[2]}**. "
        f"Completed **{len(paired)} of {summary['panel_size']}** paired cases. "
        "Each case was submitted to all three variants with the same model, temperature and token budget.",
        "",
        "| Variant | Cases | Expected phrase | Expected citation | Mean latency | Mean tokens |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, label in VARIANTS.items():
        metrics = summary["variants"].get(key)
        if metrics:
            report.append(f"| {label} | {metrics['cases']} | {metrics['assertion_match']:.1%} | "
                          f"{metrics['expected_citation_present']:.1%} | {metrics['latency_ms'] / 1000:.2f} s | "
                          f"{metrics['mean_total_tokens']:.0f} |")
    report += [
        "",
        "The assertion metric matches a labelled phrase after Unicode and whitespace normalization. "
        "Equivalent phrasing can score as a miss. The citation metric checks the expected section identifier "
        "and accepts the provider's Unicode bracket and dash forms. The base system received no policy passages.",
        "",
    ]
    report.extend(
        f"- {label} answer paths: " + ", ".join(f"{path}={count}" for path, count in summary["variants"][key]["generation_counts"].items())
        for key, label in VARIANTS.items() if key in summary["variants"]
    )
    report += [
        "",
        "See the per-case journal for generation paths and reused baseline provenance.",
        "",
        "## Cases missing a phrase or citation",
        "",
        "| Policy | Variant | Phrase matched | Expected citation present | Answer path |",
        "|---|---|---|---|---|",
    ]
    for key in paired:
        for variant, label in VARIANTS.items():
            row = selected[key, variant]
            phrase = row["assertion_match"]
            citation = row["expected_citation_present"]
            if not phrase or not citation:
                report.append(f"| {cases[key]['evidence']} | {label} | {'Yes' if phrase else 'No'} | "
                              f"{'Yes' if citation else 'No'} | {row['generation']} |")
    report += ["", "[Measured summary](live-summary.json) · [Per-case journal](live.jsonl) · [Comparison chart](live-comparison.png)"]
    (directory / "LIVE_REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
