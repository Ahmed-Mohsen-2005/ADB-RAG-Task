"""Tests for exact search, HNSW, chunking, citations and abstention.

Run:  python -m unittest -v test_search.py
"""

import unittest

import numpy as np

from chunking import chunk_document
from rag import INSUFFICIENT, KnowledgeBase, citations_are_valid
from search import HNSW, cosine, exact_search


def random_unit_vectors(n, dim, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, dim))
    return x / np.linalg.norm(x, axis=1, keepdims=True)


class ExactSearchTests(unittest.TestCase):
    def test_exact_ranking_on_a_small_example(self):
        vectors = np.array([[1, 0], [0, 1], [0.6, 0.8], [-1, 0]], dtype=float)
        query = np.array([1, 0], dtype=float)
        result = exact_search(vectors, query, k=3)
        self.assertEqual([i for i, _ in result], [0, 2, 1])
        self.assertAlmostEqual(result[0][1], 1.0)
        self.assertAlmostEqual(result[1][1], 0.6)

    def test_ties_are_broken_by_smaller_id(self):
        vectors = np.array([[0, 1], [1, 0], [1, 0]], dtype=float)
        result = exact_search(vectors, np.array([1.0, 0.0]), k=2)
        self.assertEqual([i for i, _ in result], [1, 2])

    def test_cosine(self):
        self.assertAlmostEqual(cosine([1, 0], [0, 1]), 0.0)
        self.assertAlmostEqual(cosine([2, 0], [5, 0]), 1.0)
        self.assertEqual(cosine([0, 0], [1, 0]), 0.0)


class HNSWTests(unittest.TestCase):
    def setUp(self):
        self.data = random_unit_vectors(500, 32, seed=1)
        self.index = HNSW(M=8, seed=42).build(self.data)

    def test_every_vector_is_on_layer_0(self):
        self.assertEqual(len(self.index.layers[0]), 500)

    def test_results_are_distinct_sorted_and_close_to_exact(self):
        queries = random_unit_vectors(10, 32, seed=2)
        recalls = []
        for q in queries:
            found = self.index.search(q, k=10, ef=100)
            ids = [i for i, _ in found]
            scores = [s for _, s in found]
            self.assertEqual(len(ids), 10)
            self.assertEqual(len(set(ids)), 10)
            self.assertEqual(scores, sorted(scores, reverse=True))
            truth = {i for i, _ in exact_search(self.data, q, 10)}
            recalls.append(len(truth & set(ids)) / 10)
        self.assertGreaterEqual(np.mean(recalls), 0.8)

    def test_a_stored_vector_finds_itself(self):
        found = self.index.search(self.data[123], k=1, ef=50)
        self.assertEqual(found[0][0], 123)

    def test_same_seed_builds_the_same_graph(self):
        again = HNSW(M=8, seed=42).build(self.data)
        self.assertEqual(again.entry, self.index.entry)
        self.assertEqual(again.layers[0], self.index.layers[0])


class ChunkingTests(unittest.TestCase):
    TEXT = "# Title\nintro words here\n\n## Part A\n" + " ".join(f"w{i}" for i in range(25)) + \
           "\n\n## Empty part\n\n## Code\n```python\n# not a heading\nx = 1\n```\n"

    def test_size_overlap_headings_and_no_empty_chunks(self):
        chunks = chunk_document("guide.md", self.TEXT, size=10, overlap=3)
        part_a = [c for c in chunks if c["heading"] == "Part A"]
        self.assertEqual(len(part_a), 4)                         # words 0-9, 7-16, 14-23, 21-24
        self.assertEqual(part_a[-1]["text"].split(), ["w21", "w22", "w23", "w24"])
        self.assertEqual(part_a[1]["text"].split()[:3], ["w7", "w8", "w9"])
        self.assertTrue(all(c["text"].strip() for c in chunks))  # no empty chunk
        self.assertNotIn("Empty part", [c["heading"] for c in chunks])
        self.assertIn("Code", [c["heading"] for c in chunks])    # '# not a heading' stayed text

    def test_ids_are_unique_and_keep_the_source(self):
        chunks = chunk_document("data/guides/guide.md", self.TEXT, size=10, overlap=3)
        self.assertEqual(len({c["id"] for c in chunks}), len(chunks))
        self.assertTrue(all(c["source"] == "data/guides/guide.md" for c in chunks))

    def test_bad_settings(self):
        with self.assertRaises(ValueError):
            chunk_document("g.md", self.TEXT, size=10, overlap=10)
        with self.assertRaises(ValueError):
            chunk_document("g.md", self.TEXT, size=0, overlap=0)


class RagTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kb = KnowledgeBase()

    def test_citations_point_to_retrieved_chunks(self):
        for method in ("exact", "hnsw"):
            result = self.kb.ask("Why must the log record reach disk before the data page?",
                                 k=3, method=method)
            self.assertTrue(result["supported"])
            self.assertTrue(citations_are_valid(result))
            retrieved_ids = {h["id"] for h in result["hits"]}
            for c in result["citations"]:
                self.assertIn(c["id"], retrieved_ids)
            self.assertIn("data/guides/lab08.md", [c["source"] for c in result["citations"]])

    def test_abstains_when_question_has_no_usable_embedding(self):
        result = self.kb.ask("What is the capital of France?")
        self.assertEqual(result["hits"], [])
        self.assertEqual(result["answer"], INSUFFICIENT)
        self.assertEqual(result["citations"], [])

    def test_abstains_when_no_passage_meets_the_evidence_rule(self):
        # The words exist in the guides, but a score threshold of 0.99 cannot be met.
        result = self.kb.ask("What is a fuzzy checkpoint?", min_score=0.99)
        self.assertTrue(result["hits"])
        self.assertEqual(result["answer"], INSUFFICIENT)

    def test_prompt_has_numbered_context_and_rules(self):
        result = self.kb.ask("What is a fuzzy checkpoint?", k=2)
        self.assertIn("[1] (", result["prompt"])
        self.assertIn("[2] (", result["prompt"])
        self.assertIn("ONLY the numbered evidence", result["prompt"])
        self.assertIn("Question: What is a fuzzy checkpoint?", result["prompt"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
