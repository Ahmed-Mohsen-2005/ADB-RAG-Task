"""KnowledgeLens: ask a question about the CSAI302 lab guides.

Examples:
    python main.py "What is sequential flooding in a buffer pool?"
    python main.py "What are the two WAL rules?" --method hnsw --k 5 --debug
    python main.py "What is a fuzzy checkpoint?" --diagnose
"""

import argparse
import sys

from rag import KnowledgeBase

# Windows terminals often use an old code page; this keeps symbols like "≈" from crashing.
sys.stdout.reconfigure(encoding="utf-8")


def parse_args():
    p = argparse.ArgumentParser(description="Semantic search + RAG over the CSAI302 lab guides")
    p.add_argument("question", help="the question to ask, in quotes")
    p.add_argument("--method", choices=["exact", "hnsw"], default="exact", help="search method")
    p.add_argument("--k", type=int, default=3, help="number of chunks to retrieve")
    p.add_argument("--ef", type=int, default=50, help="HNSW candidate list size")
    p.add_argument("--M", type=int, default=8, help="HNSW links per node")
    p.add_argument("--chunk-size", type=int, default=100, help="words per chunk")
    p.add_argument("--overlap", type=int, default=20, help="words shared by neighbouring chunks")
    p.add_argument("--min-score", type=float, default=0.1,
                   help="evidence rule: lowest cosine score a chunk may have")
    p.add_argument("--min-coverage", type=float, default=0.5,
                   help="evidence rule: share of question keywords the answer must contain")
    p.add_argument("--folder", default="data/guides", help="folder with the .md guides")
    p.add_argument("--debug", action="store_true", help="print the full prompt before the answer")
    p.add_argument("--diagnose", action="store_true",
                   help="print method, ranked results, prompt, answer and citations")
    return p.parse_args()


def print_hits(hits):
    if not hits:
        print("  (nothing retrieved: the question has no words the guides use)")
    for hit in hits:
        preview = hit["text"][:90].replace("\n", " ")
        print(f"  [{hit['rank']}] {hit['score']:.4f}  {hit['id']:<14} {hit['source']}")
        print(f"      heading: {hit['heading']}")
        print(f"      text:    {preview}...")


def main():
    args = parse_args()
    if args.k <= 0:
        sys.exit("--k must be a positive number")

    kb = KnowledgeBase(args.folder, args.chunk_size, args.overlap, M=args.M)
    result = kb.ask(args.question, k=args.k, method=args.method, ef=args.ef,
                    min_score=args.min_score, min_coverage=args.min_coverage)

    if args.diagnose:
        print("=== Diagnostic ===")
        print(f"Search method : {args.method} (k={args.k}, ef={args.ef}, M={args.M})")
        print(f"Chunks indexed: {len(kb.chunks)} (size={args.chunk_size}, overlap={args.overlap})")
        print(f"Evidence rule : score >= {args.min_score} and coverage >= {args.min_coverage}")
        print("\n--- Step 1: retrieval (ranked) ---")
        print_hits(result["hits"])

    if args.debug or args.diagnose:
        print("\n--- Step 2: prompt ---")
        print(result["prompt"])

    print("\n--- Answer ---" if (args.debug or args.diagnose) else "Answer:")
    print(result["answer"])

    print("\nSources:")
    if not result["citations"]:
        print("  (none)")
    for c in result["citations"]:
        print(f"  [{c['number']}] {c['id']}  ({c['source']})")

    if args.diagnose:
        print("\n--- Where did it go wrong? ---")
        if not result["hits"]:
            print("  Retrieval: no chunks found, so there was nothing to answer from.")
        elif not result["citations"]:
            print("  Retrieval found chunks, but no sentence passed the evidence rule "
                  "(answer step abstained).")
        else:
            print("  Retrieval found chunks and the answer cites them. "
                  "Check the cited text above to confirm it really answers the question.")


if __name__ == "__main__":
    main()
