# KnowledgeLens — Semantic Search and RAG over the CSAI302 Lab Guides

Lab 09 practice for CSAI302 (Advanced Database Systems).

You ask a question in plain English. The app finds the most relevant passages in the
course lab guides and answers using only those passages, with a citation for each sentence.
If the guides do not support an answer, it says so.

Everything runs offline. It needs only Python and NumPy, with no model downloads and no paid API.

## Project layout

| File | What it does |
|---|---|
| `chunking.py` | Loads the guides and splits them into overlapping word chunks. Each chunk keeps its heading. |
| `embeddings.py` | TF-IDF embeddings, written by hand with NumPy. |
| `search.py` | Cosine similarity, exact k-NN, and a simplified HNSW index. |
| `rag.py` | The pipeline: retrieve, build the prompt, write a cited extractive answer, apply the evidence rule. |
| `main.py` | Command-line app. |
| `benchmark.py` | Vector search experiment: exact search vs HNSW at ef=10 and ef=50. |
| `evaluate_rag.py` + `rag_questions.json` | The five-question RAG evaluation, plus the k and chunk-size comparisons. |
| `test_search.py` | 14 unit tests. |
| `results/` | Saved output of the benchmark and the evaluation. |
| `REPORT.md` | Design choices, results, HNSW trace, and limitations. |

## Getting the documents

The documents are the main guides of Labs 02–08 from the course repository
<https://github.com/7ossam-amir/csai302-course>. They are already copied into `data/guides/`,
so nothing needs downloading. To refresh them yourself:

```powershell
git clone https://github.com/7ossam-amir/csai302-course
foreach ($n in "02","03","04","05","06","07","08") { Copy-Item "csai302-course\labs\lab$n\README.md" "data\guides\lab$n.md" }
```

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run the app

```powershell
python main.py "Why must the log record reach disk before the data page?"
python main.py "What is a fuzzy checkpoint?" --method hnsw --k 5 --ef 50
python main.py "What are the two WAL rules?" --debug        # also prints the full prompt
python main.py "What is sequential flooding?" --diagnose    # every step: retrieval, prompt, answer, citations
```

Options:

| Option | Default | Meaning |
|---|---|---|
| `--method exact\|hnsw` | `exact` | Search method |
| `--k` | 3 | Number of chunks to retrieve |
| `--ef`, `--M` | 50, 8 | HNSW search-list size and links per node |
| `--chunk-size`, `--overlap` | 100, 20 | Chunking, in words |
| `--min-score` | 0.1 | Evidence rule: the lowest cosine score a chunk can have and still be used |
| `--min-coverage` | 0.5 | Evidence rule: the share of the question's keywords the answer must contain |
| `--debug` | off | Print the prompt before the answer |
| `--diagnose` | off | Print the method, ranked results, prompt, answer, citations, and which step failed |

## Run the experiments and tests

```powershell
python benchmark.py         # writes results/benchmark.txt
python evaluate_rag.py      # writes results/rag_evaluation.md
python -m unittest -v test_search.py
```
