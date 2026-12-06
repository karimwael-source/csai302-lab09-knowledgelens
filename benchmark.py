# Vector search experiment (Section 5): exact k-NN vs HNSW at ef=10 and ef=50.
# 1000 normalized 32-d vectors and 10 queries from a fixed seed, k=10, M fixed.
import time

import numpy as np

import hnsw
import search

SEED = 7
N, DIM, QUERIES = 1000, 32, 10
K, M = 10, 16
REPEATS = 20  # each query is timed 20 times; one query is too fast to time alone

rng = np.random.default_rng(SEED)
vectors = rng.normal(size=(N, DIM))
vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
queries = rng.normal(size=(QUERIES, DIM))
queries /= np.linalg.norm(queries, axis=1, keepdims=True)

start = time.perf_counter()
index = hnsw.build_hnsw(vectors, M=M, seed=SEED)
build_seconds = time.perf_counter() - start
print("data: %d vectors, %d dims, %d queries, seed %d | k=%d, M=%d" % (N, DIM, QUERIES, SEED, K, M))
print("HNSW build: %.2f s, layers=%d, nodes per layer=%s"
      % (build_seconds, len(index["graph"]), [len(g) for g in index["graph"]]))

# exact results are the ground truth for recall
truth = [set(i for i, _ in search.exact_knn(vectors, q, K)) for q in queries]

settings = [("exact", None), ("hnsw", 10), ("hnsw", 50)]
print("\n| Method | ef | mean recall@10 | mean query time (ms) |")
print("|---|---|---|---|")
for method, ef in settings:
    recalls = []
    times = []
    for q, true_ids in zip(queries, truth):
        if method == "exact":
            search.exact_knn(vectors, q, K)  # warm-up, not timed
            start = time.perf_counter()
            for _ in range(REPEATS):
                found = search.exact_knn(vectors, q, K)
        else:
            hnsw.hnsw_search(index, q, K, ef)  # warm-up, not timed
            start = time.perf_counter()
            for _ in range(REPEATS):
                found = hnsw.hnsw_search(index, q, K, ef)
        times.append((time.perf_counter() - start) / REPEATS * 1000)
        recalls.append(len(set(i for i, _ in found) & true_ids) / K)
    print("| %s | %s | %.3f | %.4f |" % (method, ef if ef else "-", np.mean(recalls), np.mean(times)))

# one real HNSW query trace (first query, ef=10)
trace = []
found = hnsw.hnsw_search(index, queries[0], K, 10, trace)
print("\nHNSW trace for query 0 (ef=10):")
for line in trace:
    print("  " + line)
print("  exact top-10 for comparison: %s" % [i for i, _ in search.exact_knn(vectors, queries[0], K)])
