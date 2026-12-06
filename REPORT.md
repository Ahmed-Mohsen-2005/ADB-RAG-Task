# Lab 09 Report — KnowledgeLens

All numbers below come from `python benchmark.py` (`results/benchmark.txt`) and
`python evaluate_rag.py` (`results/rag_evaluation.md`).

## 1. Design choices

**Documents.** The documents are the seven main guides of Labs 02–08 (`labs/labXX/README.md`
in the course repo), copied into `data/guides/`. I left out the practice answer files so the
collection is only the guides.

**Chunking (`chunking.py`).** Each file is first cut at its Markdown headings, ignoring `#`
lines inside code blocks, which are code comments. Each section is then cut into windows of
`size` words. The next window starts `size - overlap` words later. Chunks never cross a heading,
so every chunk keeps its heading as metadata. A chunk looks like
`{id: "lab08.md#8", source: "data/guides/lab08.md", heading, text}`. Empty sections make no
chunks. The 100/20 setting gives 181 chunks; 200/40 gives 113.

**Embeddings (`embeddings.py`).** TF-IDF written by hand with NumPy. Text is lower-cased, split
into words, stop words are removed, and a final "s" is dropped (very light stemming). Weight =
count × IDF, and every vector is scaled to length 1, so cosine similarity is a dot product.
I indexed the heading together with the chunk text, because headings like "Write-ahead
logging" are very good search words. I chose TF-IDF because it is small, offline, explainable,
and needs no model download. Its weakness, matching only exact words, shows up in the
evaluation below.

**Exact search (`search.py`).** `exact_search` computes `vectors @ query` against every chunk and
sorts by score. Ties go to the smaller id, so results are always the same.

**HNSW (`search.py`).**
- Each new vector gets a random top level `floor(-ln(U) / ln(M))` from a seeded `random.Random`,
  so the graph is the same on every run. Every vector is on layer 0.
- On each of its layers, a new vector links to its M closest existing vectors (exhaustive choice,
  which the assignment allows). Links go both ways. If a node gets too many links (2M on layer 0,
  M above), it keeps only the closest.
- The first vector, and any vector taller than all before it, becomes the entry point.
- Search walks greedily down the upper layers, then runs a best-first search on layer 0 with a
  visited set, a max-heap of candidates, and a min-heap of the best `ef` results. It stops when
  the best unexplored candidate is worse than the worst kept result. M and ef are parameters.

**Prompt (`rag.build_prompt`).** Rules first ("answer ONLY from the numbered evidence, cite with
[n], otherwise reply 'Insufficient evidence'"), then the numbered chunks with id, source and
heading, then the question.

**Answer generation (`rag.extractive_answer`).** This is an offline extractive method. It does not
use an LLM. The retrieved chunks are split into sentences, and table cells and bullets also count
as split points. Every keyword of the question is weighted by its IDF, so rare words such as
"flooding" count more than common ones such as "page". Sentences are picked greedily: each step
takes the sentence that covers the most still-uncovered keyword weight, up to 3 sentences. Each
sentence is printed with the number of the chunk it came from, so every citation is a real
retrieved chunk. `citations_are_valid` checks this.

**Evidence rule.** Both parts must pass, otherwise the answer is the fixed insufficient-evidence
message:
1. The question must have a usable embedding: at least one word the guides use. Otherwise
   nothing is retrieved.
2. Sentences can only come from chunks with cosine score ≥ `min_score` (default 0.1).
3. The chosen sentences together must contain ≥ `min_coverage` (default 50%) of the question's
   keyword weight.

Part 3 is there because a similarity score alone is not proof. A chunk can score well because
it shares common words without saying what was asked.

**Diagnostic mode.** `main.py --diagnose` prints the method and settings, the ranked chunks with
scores, the prompt, the answer, the citations, and a line saying whether the failure happened in
retrieval (nothing found) or in answering (chunks found, but nothing passed the evidence rule).

## 2. Vector search benchmark

1,000 random unit vectors, 64 dimensions, 10 queries, seed 0, k = 10, M = 8.
HNSW layer sizes (bottom → top): 1000, 129, 20, 5, 1. Build time: about 0.5 s.

| Method | Mean recall@10 | Mean query time (ms) | Vectors compared |
|---|---|---|---|
| Exact k-NN | 1.00 | 0.128 | 1000 |
| HNSW ef=10 | 0.47 | 0.197 | 159 |
| HNSW ef=50 | 0.89 | 0.516 | 432 |

(Times vary a little between runs; recall and vectors compared do not change.)

**Trade-off.** `ef` is the size of the candidate list kept on layer 0. With ef=10 the search
compares only about 16% of the vectors, but it stops early and misses half of the true top 10.
With ef=50 it explores about 2.7× more of the graph and recall rises to 0.89. Exact search is
always right but must compare every vector.

On wall-clock time exact search wins here. It is a single NumPy matrix product over only 1,000
vectors, while my HNSW is a pure-Python loop that pays for every heap push and dictionary lookup.
The number that carries over to large collections is **vectors compared**: exact search grows
linearly with n, while HNSW grows roughly with log n. Random 64-dimensional Gaussian vectors are
also a hard case for HNSW because they have no cluster structure. Real embeddings usually do
better.

## 3. HNSW trace (query 0, ef = 50)

```
entry point: node 520 on layer 4
layer 4: greedy walk from node 520 to node 520, then go down
layer 3: greedy walk from node 520 to node 520, then go down
layer 2: greedy walk from node 520 to node 255, then go down
layer 1: greedy walk from node 255 to node 946, then go down
layer 0: best-first search starts at node 946, visits 450 nodes
final candidates: [51, 960, 378, 946, 5, 199, 648, 65, 596, 985]
exact top-10:     [51, 960, 378, 946, 5, 199, 648, 975, 65, 596]
```

On layers 4 and 3 no neighbour was closer than node 520, so the search went straight down. On
layers 2 and 1 it moved to closer nodes. Layer 0 started at node 946, which is itself in the
true top 4. Nine of the ten results are correct. Node 975 was missed, and node 985 (rank 11) took
its place.

## 4. RAG evaluation (exact search, k = 3, 100/20 chunks)

The expected sources were written into `rag_questions.json` before the experiment was run. The
"Supported by text?" column is my own check of the answer against the guide text.

| # | Type | Retrieved (top 3) | Answer (short) | Citations | Supported by text? |
|---|---|---|---|---|---|
| Q1 | Direct | lab08#8 (0.485), lab08#14 (0.340), lab08#9 (0.329) | "A data page may be written to disk only after every log record that changed it is on stable storage. Log before data (undo rule)." | [1] lab08.md#8 | **Yes.** Copied word for word from Lab 8 "Write-ahead logging". |
| Q2 | Paraphrased | lab08#11 (0.224), lab08#14 (0.199), lab08#8 (0.171) | Same WAL sentence, plus "Every change is first described by a log record." | [3] lab08.md#8 | **Yes.** But the right chunk only came 3rd, because the paraphrase shares few words with it. |
| Q3 | Two passages | lab02#2 (0.151), lab02#1 (0.144), lab08#14 (0.124) | Insufficient evidence | none | **Missed.** The flooding passage (lab02#6) was not in the top 3. |
| Q4 | Unrelated | nothing (no known words) | Insufficient evidence | none | **Correct abstention.** |
| Q5 | False premise | lab07#16 (0.246), lab08#7 (0.159), lab07#21 (0.138) | Sentences about latches, locks and MVCC snapshots, and about steal/no-force | [1] lab07#16, [2] lab08#7 | **No.** The sentences are true but do not support the premise. |

All citations in all runs point to retrieved chunks (`Citations valid: True`).

### k = 2 vs k = 5 (Q3, the two-passage question)

| k | Retrieved | Result |
|---|---|---|
| 2 | lab02#2, lab02#1 | Insufficient evidence. Neither chunk talks about crashes or flooding directly. |
| 5 | adds lab08#14 and lab02#6 | Answers the flooding half ("LRU and Clock suffer from sequential flooding…" [4]) but not the crash half. Partly supported. |

For Q1 both k=2 and k=5 give the same correct answer from lab08#8. The extra chunks only add
noise to the prompt. A larger k helps questions that need several passages and does nothing for
simple ones.

### Chunk size 100/20 vs 200/40 (same embedding and exact search, k = 3)

| Question | 100/20 (181 chunks) | 200/40 (113 chunks) |
|---|---|---|
| Q1 | lab08#8 at rank 1 (0.485). Correct answer. | The WAL text is inside a bigger chunk, at rank 3. Same correct answer. |
| Q3 | Abstains | The bigger lab02 chunk now holds the flooding text, so the flooding half is answered. The crash half is still missing. |

Bigger chunks fit more facts into each of the k slots, which helped Q3. But they also mix
several topics, so the similarity scores mean less. With 200 words the correct WAL chunk for Q1
dropped from rank 1 to rank 3.

## 5. Failures explained

**Q5 is a generation failure (false premise).** Retrieval did its job: it found the Lab 7 passage
that defines latches, locks and MVCC snapshots. The answer step then failed. My evidence rule
checks that the question's *words* (MVCC, lock, …) appear in the chosen sentences, and they do.
It cannot check that the sentences *agree with the claim* in the question. In fact the cited
sentence shows that Lab 7 treats locks and MVCC as separate tools, which contradicts the premise.
An LLM told to "answer only from evidence" might notice this, but a keyword-overlap answerer
cannot. The diagnostic output shows this clearly: retrieval is fine, so the fault is in the
answer step. A fix would be a check for negation or contradiction, or an NLI model.

**Q3 is a retrieval limitation.** TF-IDF splits the question's weight across two topics, so each
correct chunk scores only half as well and falls below more general Lab 2 chunks. The crash
answer, "the buffer pool and every dirty page in it", lives in a table cell of lab08#14. That
cell does not contain the words "lose" or "crash", which sit in the table header ("Lost"), so the
extractive step cannot connect them.

**Q2 shows the paraphrase weakness.** Words like "flushed", "modified" and "saved" barely appear
in the right passage, so its score fell from 0.485 (Q1) to 0.171. A pretrained sentence-embedding
model would match meaning instead of exact words.

## 6. Tests

`python -m unittest -v test_search.py` runs 14 tests. All pass:

- exact ranking on a hand-made example, tie-breaking, cosine;
- HNSW: every vector on layer 0, results are distinct and sorted with recall ≥ 0.8 at ef=100, a
  stored vector finds itself, the same seed builds the same graph;
- chunking: size and overlap, headings kept, no empty chunks, `#` inside code ignored, unique
  ids, bad settings rejected;
- RAG: citations point to retrieved chunks (exact and HNSW), abstention with no usable embedding,
  abstention when no chunk passes the evidence rule, prompt format.

## 7. Limitations and simplifications

- TF-IDF matches exact words only, with no synonyms. The light stemming only handles plurals.
- The answers are copied sentences, not written prose. They can be choppy, and they cannot
  combine facts in new words.
- The evidence rule measures keyword coverage, not truth (see Q5).
- The HNSW build is exhaustive (O(n²)) and keeps links by simple distance pruning. This is fine
  for a few thousand vectors, but it is not the production heuristic.
- Nothing is saved to disk. The index is rebuilt on every run, which takes under a second.
