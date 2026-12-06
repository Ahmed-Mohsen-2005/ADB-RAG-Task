"""RAG evaluation: run the five questions, then compare k and chunk sizes.

For every question we record the retrieved sources and scores, the answer,
the citations, and two automatic checks:
  * citations valid  - every [n] points to a chunk that was really retrieved
  * outcome          - for answerable questions: did the answer cite an expected source?
                       for unsupported questions: did the system abstain?
The final "is it really supported by the text?" verdict is checked by hand in REPORT.md.

Run:  python evaluate_rag.py       (also writes results/rag_evaluation.md)
"""

import json
import sys
from pathlib import Path

from rag import INSUFFICIENT, KnowledgeBase, citations_are_valid

sys.stdout.reconfigure(encoding="utf-8")

METHOD = "exact"   # the same search method is used for every comparison
K = 3


def outcome(question, result):
    expected = set(question["expected_sources"])
    cited = {c["source"] for c in result["citations"]}
    if not expected:
        return "abstained (correct)" if result["answer"] == INSUFFICIENT else "answered (should abstain)"
    if result["answer"] == INSUFFICIENT:
        return "abstained (missed answer)"
    if expected <= cited:
        return "cites all expected sources"
    if expected & cited:
        return "cites some expected sources"
    return "cites wrong sources"


def describe(question, result):
    lines = [f"### {question['id']} - {question['type']}",
             f"**Question:** {question['question']}  ",
             f"**Expected sources:** {', '.join(question['expected_sources']) or 'none (unsupported)'}",
             "",
             "| Rank | Chunk | Source | Score |",
             "|---|---|---|---|"]
    for h in result["hits"]:
        lines.append(f"| {h['rank']} | {h['id']} | {h['source']} | {h['score']:.4f} |")
    if not result["hits"]:
        lines.append("| - | (nothing retrieved) | - | - |")
    cites = ", ".join(f"[{c['number']}] {c['id']}" for c in result["citations"]) or "none"
    lines += ["",
              f"**Answer:** {result['answer']}  ",
              f"**Citations:** {cites}  ",
              f"**Citations valid:** {citations_are_valid(result)}  ",
              f"**Outcome:** {outcome(question, result)}",
              ""]
    return lines


def compare_row(label, question, result):
    sources = ", ".join(f"{h['id']} ({h['score']:.3f})" for h in result["hits"])
    answer = result["answer"] if len(result["answer"]) < 160 else result["answer"][:157] + "..."
    return f"| {label} | {sources} | {answer} | {outcome(question, result)} |"


def main():
    questions = json.loads(Path("rag_questions.json").read_text(encoding="utf-8"))
    kb = KnowledgeBase(chunk_size=100, overlap=20)

    lines = ["# RAG evaluation results", "",
             f"Search method: {METHOD}, k={K}, chunks: 100 words / 20 overlap, "
             f"{len(kb.chunks)} chunks, evidence rule: score >= 0.1 and coverage >= 0.5", ""]

    lines += ["## Five questions", ""]
    for q in questions:
        lines += describe(q, kb.ask(q["question"], k=K, method=METHOD))

    big_kb = KnowledgeBase(chunk_size=200, overlap=40)
    for qid in ("Q1", "Q3"):
        q = next(item for item in questions if item["id"] == qid)

        lines += [f"## {qid}: k = 2 vs k = 5 (100-word chunks, {METHOD})", "",
                  "| Setting | Retrieved (score) | Answer | Outcome |", "|---|---|---|---|"]
        for k in (2, 5):
            lines.append(compare_row(f"k={k}", q, kb.ask(q["question"], k=k, method=METHOD)))

        lines += ["", f"## {qid}: chunk size 100/20 vs 200/40 (k={K}, {METHOD})", "",
                  "| Setting | Retrieved (score) | Answer | Outcome |", "|---|---|---|---|"]
        lines.append(compare_row(f"100/20 ({len(kb.chunks)} chunks)", q,
                                 kb.ask(q["question"], k=K, method=METHOD)))
        lines.append(compare_row(f"200/40 ({len(big_kb.chunks)} chunks)", q,
                                 big_kb.ask(q["question"], k=K, method=METHOD)))
        lines.append("")

    report = "\n".join(lines)
    print(report)
    Path("results").mkdir(exist_ok=True)
    Path("results/rag_evaluation.md").write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
