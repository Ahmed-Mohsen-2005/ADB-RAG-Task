"""Vector search experiment: exact k-NN vs HNSW (ef=10 and ef=50).

1,000 random unit vectors of 64 dimensions and 10 queries, all from a fixed seed.
For each setting we report mean recall@10 (against exact search), mean query time,
and how many vectors were compared with the query (the cost that does not depend
on how fast Python or NumPy is).
Then we print the trace of one real HNSW query.

Run:  python benchmark.py          (also writes results/benchmark.txt)
"""

import time
from pathlib import Path

import numpy as np

from search import HNSW, exact_search

N, DIM, QUERIES, K, M, SEED = 1000, 64, 10, 10, 8, 0


def unit_vectors(rng, n, dim):
    x = rng.normal(size=(n, dim))
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def timed(fn):
    """Run fn() and return (its result, seconds it took)."""
    start = time.perf_counter()
    result = fn()
    return result, time.perf_counter() - start


def main():
    rng = np.random.default_rng(SEED)
    data = unit_vectors(rng, N, DIM)
    queries = unit_vectors(rng, QUERIES, DIM)

    index, build_time = timed(lambda: HNSW(M=M, seed=42).build(data))
    truth = [{i for i, _ in exact_search(data, q, K)} for q in queries]

    lines = [
        f"Data: {N} random unit vectors, dim={DIM}, {QUERIES} queries, k={K}, M={M}, seed={SEED}",
        f"HNSW build time: {build_time:.2f} s, layer sizes (bottom -> top): "
        f"{[len(layer) for layer in index.layers]}",
        "",
        f"{'Method':<14}{'Recall@10':>10}{'Mean query time (ms)':>24}{'Vectors compared':>20}",
        "-" * 68,
    ]

    settings = [("Exact k-NN", None), ("HNSW ef=10", 10), ("HNSW ef=50", 50)]
    for name, ef in settings:
        recalls, times, compared = [], [], []
        for q, true_ids in zip(queries, truth):
            if ef is None:
                found, seconds = timed(lambda: exact_search(data, q, K))
                compared.append(N)
            else:
                found, seconds = timed(lambda: index.search(q, K, ef=ef))
                compared.append(index.last_trace["visited_on_layer0"])
            recalls.append(len(true_ids & {i for i, _ in found}) / K)
            times.append(seconds * 1000)
        lines.append(f"{name:<14}{np.mean(recalls):>10.2f}{np.mean(times):>24.3f}"
                     f"{np.mean(compared):>20.0f}")

    # Trace of one real query.
    index.search(queries[0], K, ef=50)
    trace = index.last_trace
    lines += ["", "HNSW trace for query 0 (ef=50):",
              f"  entry point: node {trace['entry_point']} on layer {trace['top_layer']}"]
    for step in trace["layer_steps"]:
        lines.append(f"  layer {step['layer']}: greedy walk from node {step['from']} "
                     f"to node {step['to']}, then go down")
    lines += [f"  layer 0: best-first search starts at node {trace['layer0_start']}, "
              f"visits {trace['visited_on_layer0']} nodes",
              f"  final candidates: {trace['final_candidates']}",
              f"  exact top-10:     {[i for i, _ in exact_search(data, queries[0], K)]}"]

    report = "\n".join(lines)
    print(report)
    Path("results").mkdir(exist_ok=True)
    Path("results/benchmark.txt").write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
