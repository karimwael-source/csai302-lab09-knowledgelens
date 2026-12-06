import numpy as np

import chunking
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
