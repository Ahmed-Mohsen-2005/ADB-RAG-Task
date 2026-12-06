"""Vector search: exact k-NN and a simplified HNSW graph.

All vectors are expected to be unit length, so cosine similarity is just a
dot product. A bigger score means "more similar".
"""

import heapq
import math
import random

import numpy as np


def cosine(a, b):
    """Cosine similarity of two vectors (0 if either is all zeros)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    lengths = np.linalg.norm(a) * np.linalg.norm(b)
    if lengths == 0:
        return 0.0
    return float(a @ b / lengths)


def exact_search(vectors, query, k):
    """Compare the query with every vector and return the best k as (id, score).

    Ties are broken by the smaller id, so the result is always the same.
    """
    scores = np.asarray(vectors) @ np.asarray(query)
    order = np.argsort(-scores, kind="stable")[:k]
    return [(int(i), float(scores[i])) for i in order]


class HNSW:
    """A small Hierarchical Navigable Small World index.

    Every vector lives on layer 0. Each vector also gets a random top layer,
    so higher layers hold fewer and fewer vectors and work like "express lanes".
    """

    def __init__(self, M=8, seed=42):
        self.M = M                         # links per node on upper layers
        self.max_links_0 = 2 * M           # layer 0 is allowed twice as many
        self.rng = random.Random(seed)     # fixed seed -> same levels every run
        self.level_factor = 1 / math.log(M)
        self.vectors = []
        self.layers = []                   # layers[l] = {node: [neighbour ids]}
        self.entry = None                  # entry point = a node on the top layer
        self.top = -1                      # the highest layer in the graph
        self.last_trace = None

    def __len__(self):
        return len(self.vectors)

    def random_level(self):
        """Pick a top layer: 0 most of the time, higher ones rarely."""
        return int(-math.log(1 - self.rng.random()) * self.level_factor)

    def similarity(self, query, node):
        return float(self.vectors[node] @ query)

    # ------------------------------------------------------------- building
    def add(self, vector):
        node = len(self.vectors)
        self.vectors.append(np.asarray(vector, dtype=float))
        level = self.random_level()

        while len(self.layers) <= level:
            self.layers.append({})

        for layer in range(level + 1):
            # Exhaustive neighbour choice: link to the M closest nodes already here.
            existing = list(self.layers[layer])
            existing.sort(key=lambda other: -self.similarity(self.vectors[node], other))
            neighbours = existing[:self.M]

            self.layers[layer][node] = neighbours
            for other in neighbours:
                self.layers[layer][other].append(node)   # links go both ways
                self.trim(layer, other)

        # A node taller than everyone before it becomes the new entry point.
        if level > self.top:
            self.entry, self.top = node, level
        return node

    def trim(self, layer, node):
        """Keep only the closest neighbours when a node has too many links."""
        limit = self.max_links_0 if layer == 0 else self.M
        links = self.layers[layer][node]
        if len(links) > limit:
            links.sort(key=lambda other: -self.similarity(self.vectors[node], other))
            del links[limit:]

    def build(self, vectors):
        for v in vectors:
            self.add(v)
        return self

    # ------------------------------------------------------------- searching
    def greedy_step(self, query, start, layer):
        """On one upper layer, keep moving to a closer neighbour until none is closer."""
        current = start
        best = self.similarity(query, current)
        improved = True
        while improved:
            improved = False
            for other in self.layers[layer][current]:
                score = self.similarity(query, other)
                if score > best:
                    current, best, improved = other, score, True
        return current

    def search_layer0(self, query, start, ef):
        """Best-first search on layer 0, keeping the `ef` best nodes seen so far."""
        visited = {start}
        score = self.similarity(query, start)
        candidates = [(-score, start)]   # max-heap (scores negated): what to explore next
        best = [(score, start)]          # min-heap: the ef best found, worst on top

        while candidates:
            neg_score, node = heapq.heappop(candidates)
            if len(best) >= ef and -neg_score < best[0][0]:
                break  # the closest unexplored node is worse than everything we keep

            for other in self.layers[0][node]:
                if other in visited:
                    continue
                visited.add(other)
                score = self.similarity(query, other)
                if len(best) < ef or score > best[0][0]:
                    heapq.heappush(candidates, (-score, other))
                    heapq.heappush(best, (score, other))
                    if len(best) > ef:
                        heapq.heappop(best)

        return sorted(best, key=lambda pair: (-pair[0], pair[1])), len(visited)

    def search(self, query, k, ef=50):
        """Return the best k nodes as (id, score). Also saves a trace in self.last_trace."""
        if self.entry is None:
            return []
        query = np.asarray(query, dtype=float)

        current = self.entry
        path = []
        for layer in range(self.top, 0, -1):
            nxt = self.greedy_step(query, current, layer)
            path.append({"layer": layer, "from": current, "to": nxt})
            current = nxt

        found, visited = self.search_layer0(query, current, max(ef, k))
        results = [(node, score) for score, node in found[:k]]

        self.last_trace = {
            "entry_point": self.entry,
            "top_layer": self.top,
            "layer_steps": path,
            "layer0_start": current,
            "visited_on_layer0": visited,
            "final_candidates": [node for node, _ in results],
        }
        return results
