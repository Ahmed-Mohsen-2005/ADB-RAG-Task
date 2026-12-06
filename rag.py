"""The RAG pipeline: retrieve chunks, build a prompt, write a cited answer.

The answer is made offline by an extractive method: it copies the sentences
from the retrieved chunks that best cover the question and cites each one.
No paid API or downloaded model is needed.
"""

import re

import numpy as np

from chunking import chunk_all
from embeddings import TfidfEmbedder, keywords
from search import HNSW, exact_search

INSUFFICIENT = "Insufficient evidence: the course guides do not answer this question."

# Words that say *how* to answer, not *what* the question is about.
QUESTION_WORDS = {"mean", "explain", "describe", "list", "give", "tell", "lab", "guide", "course"}


class KnowledgeBase:
    def __init__(self, folder="data/guides", chunk_size=100, overlap=20, M=8, seed=42):
        self.chunks = chunk_all(folder, chunk_size, overlap)
        texts = [c["heading"] + " " + c["text"] for c in self.chunks]  # heading helps search
        self.embedder = TfidfEmbedder().fit(texts)
        self.vectors = self.embedder.embed_many(texts)
        self.hnsw = HNSW(M=M, seed=seed).build(self.vectors)

    # ------------------------------------------------------------ retrieval
    def retrieve(self, question, k=3, method="exact", ef=50):
        """Return the top k chunks for the question, best first, each with its score."""
        if method not in ("exact", "hnsw"):
            raise ValueError("method must be 'exact' or 'hnsw'")

        query = self.embedder.embed(question)
        if not np.any(query):
            return []  # no known words -> no usable embedding

        if method == "exact":
            hits = exact_search(self.vectors, query, k)
        else:
            hits = self.hnsw.search(query, k, ef)

        return [{**self.chunks[i], "rank": rank, "score": round(score, 4)}
                for rank, (i, score) in enumerate(hits, start=1)]

    def word_weight(self, word):
        """The IDF of a word. A word the guides never use counts as the rarest."""
        index = self.embedder.word_index.get(word)
        if index is None:
            return float(self.embedder.idf.max())
        return float(self.embedder.idf[index])

    # --------------------------------------------------------- full pipeline
    def ask(self, question, k=3, method="exact", ef=50, min_score=0.1, min_coverage=0.5):
        hits = self.retrieve(question, k, method, ef)
        prompt = build_prompt(question, hits)
        answer, citations = extractive_answer(question, hits, self.word_weight,
                                              min_score, min_coverage)
        return {
            "question": question,
            "method": method,
            "k": k,
            "hits": hits,
            "prompt": prompt,
            "answer": answer,
            "citations": citations,
            "supported": bool(citations),
        }


def build_prompt(question, hits):
    """A numbered context plus the question and the rules for answering."""
    lines = [
        "Answer the question using ONLY the numbered evidence below.",
        "Cite every fact with the number of its passage in square brackets, like [1].",
        f'If the evidence does not answer the question, reply exactly: "{INSUFFICIENT}"',
        "",
        "Evidence:",
    ]
    for hit in hits:
        lines.append(f"[{hit['rank']}] ({hit['id']} | {hit['source']} | {hit['heading']})")
        lines.append(hit["text"])
    if not hits:
        lines.append("(no passages were retrieved)")
    lines += ["", f"Question: {question}", "Answer:"]
    return "\n".join(lines)


def split_sentences(text):
    """Cut a chunk into sentences. Also cuts at bullet points and table cells,
    and removes Markdown symbols such as ** and backticks."""
    text = re.sub(r"[*`#>]", "", text)
    parts = re.split(r"(?<=[.!?])\s+|\s+-\s+|\s*\|\s*", text)
    return [p.strip() for p in parts if len(p.split()) >= 4]


def extractive_answer(question, hits, weight, min_score=0.1, min_coverage=0.5,
                      max_sentences=3):
    """Pick the sentences that together cover the question best, and cite them.

    Each keyword of the question counts by its IDF weight, so rare words such
    as "flooding" matter more than common ones such as "page".

    We pick sentences one at a time (greedy): each time we take the sentence
    that covers the most keywords that are still uncovered. This lets a
    two-part question be answered by two sentences from two passages.

    Evidence rule (both parts must pass):
      1. a sentence may only come from a chunk whose cosine score >= `min_score`;
      2. the chosen sentences together must cover >= `min_coverage` of the
         question's keyword weight.
    A high cosine score alone is never enough: the words must really be there.
    """
    wanted = [w for w in keywords(question) if w not in QUESTION_WORDS]
    if not wanted or not hits:
        return INSUFFICIENT, []

    # Every usable sentence together with the keywords it contains.
    sentences = []
    for hit in hits:
        if hit["score"] < min_score:
            continue
        for sentence in split_sentences(hit["text"]):
            found = set(wanted) & set(keywords(sentence))
            if found:
                sentences.append((sentence, hit, found))

    uncovered = set(wanted)
    chosen = []
    for _ in range(max_sentences):
        def gain(item):
            return sum(weight(w) for w in item[2] & uncovered)
        if not sentences:
            break
        # Most new coverage first; on a tie, the better-ranked chunk wins.
        best = max(sentences, key=lambda item: (gain(item), -item[1]["rank"]))
        if gain(best) == 0:
            break
        chosen.append(best)
        uncovered -= best[2]
        sentences.remove(best)

    total = sum(weight(w) for w in wanted)
    coverage = 1 - sum(weight(w) for w in uncovered) / total
    if not chosen or coverage < min_coverage:
        return INSUFFICIENT, []

    parts, citations = [], []
    for sentence, hit, _ in chosen:
        parts.append(f"{sentence} [{hit['rank']}]")
        if hit["rank"] not in [c["number"] for c in citations]:
            citations.append({"number": hit["rank"], "id": hit["id"], "source": hit["source"]})

    return " ".join(parts), citations


def citations_are_valid(result):
    """Every [n] in the answer must point to a chunk that was really retrieved."""
    retrieved = {hit["rank"] for hit in result["hits"]}
    used = {int(n) for n in re.findall(r"\[(\d+)\]", result["answer"])}
    return used <= retrieved
