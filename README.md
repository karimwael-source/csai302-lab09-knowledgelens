# KnowledgeLens (CSAI302 Lab 09)

KnowledgeLens answers questions about the CSAI302 lab guides. It splits the Markdown guides of Labs 02–08 into chunks, embeds them with `BAAI/bge-small-en-v1.5`, finds the closest chunks with exact cosine k-NN or a simplified HNSW graph, and builds an answer from the best sentences of those chunks, each one cited. When no retrieved chunk passes the evidence rule, it says so and does not answer.

Everything except the embedding model is implemented in this repository: chunking, cosine search, HNSW, the evidence rule, prompt construction and the extractive answer. No FAISS, hnswlib, vector database, RAG framework or paid API is used.

## Files

| File | Purpose |
|---|---|
| `main.py` | Command-line app |
| `chunking.py` | Loads the guides and splits them into word chunks per section |
| `embeddings.py` | BGE model wrapper and token-length (truncation) check |
| `search.py` | Cosine similarity and exact k-NN |
| `hnsw.py` | Simplified HNSW index, search and trace |
| `rag.py` | Retrieval, evidence rule, prompt and cited extractive answer |
| `benchmark.py` | Exact vs HNSW experiment (Section 5) |
| `evaluate_rag.py`, `rag_questions.json` | RAG evaluation on five questions plus k and chunk-size comparisons |
| `tune_evidence.py` | Picks the similarity threshold on 12 questions that are not part of the evaluation |
| `test_search.py` | Six pytest tests |
| `*_output.txt`, `rag_results.json` | Saved outputs of the runs used in `REPORT.md` |

## Setup

Python 3.13 was used. From the project folder (PowerShell on Windows):

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

On Linux or macOS use `.venv/bin/python` instead. On Linux, installing `torch` from `https://download.pytorch.org/whl/cpu` first avoids the large CUDA build.

The first run downloads the embedding model (about 130 MB) from Hugging Face into the local cache. It is not part of this submission.

## Getting the documents

The corpus is every `.md` file under `labs/lab02` to `labs/lab08` of the course repository (19 files) at commit `277562d`:

```powershell
git clone https://github.com/7ossam-amir/csai302-course course_repo
git -C course_repo checkout 277562d
```

All scripts expect the clone at `./course_repo`.

## Running the app

```powershell
.\.venv\Scripts\python main.py "What are the three passes that ARIES runs to recover after a crash?"
```

Options:

| Option | Default | Meaning |
|---|---|---|
| `--method exact\|hnsw` | `exact` | search method |
| `-k` | 5 | number of chunks retrieved |
| `--chunk-size`, `--overlap` | 100, 20 | chunking in words |
| `--min-score` | 0.65 | evidence rule: minimum cosine similarity |
| `--min-overlap` | 1 | evidence rule: content words a chunk must share with the question (0 turns it off) |
| `--M`, `--ef` | 16, 50 | HNSW parameters |
| `--debug` | off | print the full prompt before the answer is generated |
| `--diagnose` | off | print method, HNSW trace, ranked chunks with PASS/fail, prompt, answer and citations |

Example with HNSW and the diagnostic output:

```powershell
.\.venv\Scripts\python main.py "How does an LSM tree handle writes?" --method hnsw -k 3 --diagnose
```

Each run embeds the corpus again, which takes about 20 seconds on a CPU.

## Experiments and tests

```powershell
.\.venv\Scripts\python benchmark.py
.\.venv\Scripts\python evaluate_rag.py
.\.venv\Scripts\python tune_evidence.py
.\.venv\Scripts\python -m pytest -q test_search.py
```

`benchmark.py` needs no documents or model. `evaluate_rag.py` writes `rag_results.json`. The tests load the embedding model for the two RAG tests.
