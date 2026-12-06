# RAG evaluation results

Search method: exact, k=3, chunks: 100 words / 20 overlap, 181 chunks, evidence rule: score >= 0.1 and coverage >= 0.5

## Five questions

### Q1 - direct factual
**Question:** Why must the log record reach disk before the data page?  
**Expected sources:** data/guides/lab08.md

| Rank | Chunk | Source | Score |
|---|---|---|---|
| 1 | lab08.md#8 | data/guides/lab08.md | 0.4853 |
| 2 | lab08.md#14 | data/guides/lab08.md | 0.3401 |
| 3 | lab08.md#9 | data/guides/lab08.md | 0.3293 |

**Answer:** A data page may be written to disk only after every log record that changed it is on stable storage. [1] Log before data (undo rule). [1]  
**Citations:** [1] lab08.md#8  
**Citations valid:** True  
**Outcome:** cites all expected sources

### Q2 - paraphrased
**Question:** Before a modified page is flushed, what has to be saved to stable storage first?  
**Expected sources:** data/guides/lab08.md

| Rank | Chunk | Source | Score |
|---|---|---|---|
| 1 | lab08.md#11 | data/guides/lab08.md | 0.2238 |
| 2 | lab08.md#14 | data/guides/lab08.md | 0.1989 |
| 3 | lab08.md#8 | data/guides/lab08.md | 0.1710 |

**Answer:** A data page may be written to disk only after every log record that changed it is on stable storage. [3] Log before data (undo rule). [3] Every change is first described by a log record. [3]  
**Citations:** [3] lab08.md#8  
**Citations valid:** True  
**Outcome:** cites all expected sources

### Q3 - two passages
**Question:** What does the buffer pool lose in a crash, and which replacement policy handles sequential flooding?  
**Expected sources:** data/guides/lab02.md, data/guides/lab08.md

| Rank | Chunk | Source | Score |
|---|---|---|---|
| 1 | lab02.md#2 | data/guides/lab02.md | 0.1509 |
| 2 | lab02.md#1 | data/guides/lab02.md | 0.1438 |
| 3 | lab08.md#14 | data/guides/lab08.md | 0.1238 |

**Answer:** Insufficient evidence: the course guides do not answer this question.  
**Citations:** none  
**Citations valid:** True  
**Outcome:** abstained (missed answer)

### Q4 - unrelated
**Question:** What is the capital of France?  
**Expected sources:** none (unsupported)

| Rank | Chunk | Source | Score |
|---|---|---|---|
| - | (nothing retrieved) | - | - |

**Answer:** Insufficient evidence: the course guides do not answer this question.  
**Citations:** none  
**Citations valid:** True  
**Outcome:** abstained (correct)

### Q5 - misleading (false premise)
**Question:** Why does Lab 7 say MVCC removes the need for any locks?  
**Expected sources:** none (unsupported)

| Rank | Chunk | Source | Score |
|---|---|---|---|
| 1 | lab07.md#16 | data/guides/lab07.md | 0.2456 |
| 2 | lab08.md#7 | data/guides/lab08.md | 0.1593 |
| 3 | lab07.md#21 | data/guides/lab07.md | 0.1379 |

**Answer:** A latch is a short-lived mechanism for protecting an internal data structure; a transaction lock coordinates access to a database resource; an MVCC snapshot decides which committed versions a reader can see. [1] Forcing every page to disk at commit would remove case 1, and forbidding the buffer manager from writing uncommitted pages would remove case 2, but both make the system slow and inflexible. [2] Real systems choose steal (uncommitted pages may be written) and no-force (committed pages need not be written at commit). [2]  
**Citations:** [1] lab07.md#16, [2] lab08.md#7  
**Citations valid:** True  
**Outcome:** answered (should abstain)

## Q1: k = 2 vs k = 5 (100-word chunks, exact)

| Setting | Retrieved (score) | Answer | Outcome |
|---|---|---|---|
| k=2 | lab08.md#8 (0.485), lab08.md#14 (0.340) | A data page may be written to disk only after every log record that changed it is on stable storage. [1] Log before data (undo rule). [1] | cites all expected sources |
| k=5 | lab08.md#8 (0.485), lab08.md#14 (0.340), lab08.md#9 (0.329), lab08.md#19 (0.317), lab08.md#13 (0.317) | A data page may be written to disk only after every log record that changed it is on stable storage. [1] Log before data (undo rule). [1] | cites all expected sources |

## Q1: chunk size 100/20 vs 200/40 (k=3, exact)

| Setting | Retrieved (score) | Answer | Outcome |
|---|---|---|---|
| 100/20 (181 chunks) | lab08.md#8 (0.485), lab08.md#14 (0.340), lab08.md#9 (0.329) | A data page may be written to disk only after every log record that changed it is on stable storage. [1] Log before data (undo rule). [1] | cites all expected sources |
| 200/40 (113 chunks) | lab08.md#5 (0.504), lab08.md#7 (0.368), lab08.md#8 (0.358) | A data page may be written to disk only after every log record that changed it is on stable storage. [1] Log before data (undo rule). [1] | cites all expected sources |

## Q3: k = 2 vs k = 5 (100-word chunks, exact)

| Setting | Retrieved (score) | Answer | Outcome |
|---|---|---|---|
| k=2 | lab02.md#2 (0.151), lab02.md#1 (0.144) | Insufficient evidence: the course guides do not answer this question. | abstained (missed answer) |
| k=5 | lab02.md#2 (0.151), lab02.md#1 (0.144), lab08.md#14 (0.124), lab02.md#6 (0.124), lab02.md#5 (0.121) | - hot+scan: LRU and Clock suffer from sequential flooding — scan pages that are read only once push the hot pages out. [4] Hit ratio per policy × buffer size... | cites some expected sources |

## Q3: chunk size 100/20 vs 200/40 (k=3, exact)

| Setting | Retrieved (score) | Answer | Outcome |
|---|---|---|---|
| 100/20 (181 chunks) | lab02.md#2 (0.151), lab02.md#1 (0.144), lab08.md#14 (0.124) | Insufficient evidence: the course guides do not answer this question. | abstained (missed answer) |
| 200/40 (113 chunks) | lab02.md#1 (0.191), lab02.md#4 (0.137), lab08.md#8 (0.126) | - hot+scan: LRU and Clock suffer from sequential flooding — scan pages that are read only once push the hot pages out. [2] Hit ratio per policy × buffer size... | cites some expected sources |

