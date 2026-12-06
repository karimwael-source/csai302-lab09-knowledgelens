import re

import numpy as np
import pytest

import chunking
import embeddings
import hnsw
import rag
import search

SAMPLE = """# Lab Guide
Intro words here.

## Setup
one two three four five six seven eight nine ten eleven twelve

```bash
# this is a shell comment, not a heading
echo hi
```

## Empty Section

## Last
final words
"""


def test_chunking_sizes_overlap_headings_and_ids():
    chunks = chunking.chunk_markdown("labs/lab99/README.md", SAMPLE, 5, 2)

    # no empty chunks, unique ids, every chunk keeps its source path
    assert all(c["text"].strip() for c in chunks)
    assert len(set(c["id"] for c in chunks)) == len(chunks)
    assert all(c["source"] == "labs/lab99/README.md" for c in chunks)

    # no chunk is longer than the chunk size
    assert all(len(c["text"].split()) <= 5 for c in chunks)

    # the section heading is kept, and "# this is a shell comment" is not a heading
    setup = [c for c in chunks if c["heading"] == "Setup"]
    assert setup[0]["text"].split()[:5] == ["one", "two", "three", "four", "five"]
    assert setup[1]["text"].split()[:2] == ["four", "five"]  # 2-word overlap
    assert "shell" in " ".join(c["text"] for c in setup)
    assert "Empty Section" not in [c["heading"] for c in chunks]
    assert chunks[-1]["heading"] == "Last"


def test_chunking_rejects_bad_overlap():
    try:
        chunking.chunk_markdown("x.md", SAMPLE, 5, 5)
        assert False, "overlap >= size should fail"
    except ValueError:
        pass


def test_exact_knn_ranking():
    # vectors are NOT normalized, so this also checks that cosine divides by length
    vectors = np.array([[1.0, 0.0], [10.0, 10.0], [0.0, 3.0], [-1.0, 0.0]])
    query = np.array([2.0, 1.0])

    results = search.exact_knn(vectors, query, 3)

    # the long vector [10, 10] wins: cosine ignores length, only direction counts
    assert [i for i, _ in results] == [1, 0, 2]
    assert abs(results[0][1] - 3 / np.sqrt(10)) < 1e-9
    assert abs(results[1][1] - 2 / np.sqrt(5)) < 1e-9
    # k larger than the collection returns every vector once, best first
    assert [i for i, _ in search.exact_knn(vectors, query, 10)] == [1, 0, 2, 3]


def test_hnsw_structure_and_results():
    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(300, 16))
    index = hnsw.build_hnsw(vectors, M=8, seed=42)

    # every vector is in layer 0, and the entry point sits on the top layer
    assert len(index["graph"][0]) == 300
    assert index["levels"][index["entry"]] == len(index["graph"]) - 1
    # the same seed gives the same levels
    assert hnsw.build_hnsw(vectors, M=8, seed=42)["levels"] == index["levels"]

    recalls = []
    for q in rng.normal(size=(10, 16)):
        trace = []
        found = hnsw.hnsw_search(index, q, 10, ef=50, trace=trace)
        ids = [i for i, _ in found]
        assert len(ids) == 10 and len(set(ids)) == 10  # k distinct results
        assert all(a[1] >= b[1] for a, b in zip(found, found[1:]))  # best first
        exact = [i for i, _ in search.exact_knn(vectors, q, 10)]
        recalls.append(len(set(ids) & set(exact)) / 10)
    assert np.mean(recalls) >= 0.9
    assert trace[0].startswith("entry point")


TINY_GUIDE = """# Write-ahead logging
The write-ahead log stores every change before the data page is written to disk.
After a crash the log is replayed to redo committed changes.

# Buffer pool
The buffer pool caches disk pages in memory.
LRU evicts the least recently used page when the pool is full.
"""


@pytest.fixture(scope="module")
def tiny():
    model = embeddings.load_model()
    chunks = chunking.chunk_markdown("labs/tiny.md", TINY_GUIDE, 40, 10)
    return model, rag.build_index(chunks, model, M=4)


def test_citations_resolve_to_retrieved_chunks(tiny):
    model, index = tiny
    result = rag.answer_question(index, model, "What happens to the log after a crash?", k=2, method="hnsw")

    assert result["status"] == "answered"
    retrieved = [hit["id"] for hit in result["hits"]]
    numbers = re.findall(r"\[(\d+)\]", result["answer"])
    assert numbers
    # every [n] in the answer points to a retrieved chunk, and so does every citation
    assert all(1 <= int(n) <= len(retrieved) for n in numbers)
    assert result["citations"] and all(c["id"] in retrieved for c in result["citations"])
    assert "crash" in result["answer"]


def test_rag_abstains_without_evidence(tiny):
    model, index = tiny
    for question in ["???", "Who won the 2018 football world cup?"]:
        result = rag.answer_question(index, model, question, k=2, method="exact")
        assert result["status"] == "insufficient_evidence"
        assert result["citations"] == []
