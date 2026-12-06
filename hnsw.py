# Simplified HNSW (Hierarchical Navigable Small World) index.
# index["graph"][layer][node] is the neighbor list of node on that layer.
import heapq

import numpy as np


def build_hnsw(vectors, M=16, seed=42):
    unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    rng = np.random.default_rng(seed)
    ml = 1 / np.log(M)  # level multiplier: about 1/M of nodes go up each layer
    index = {"vectors": unit, "levels": [], "graph": [], "entry": None, "M": M}
    graph = index["graph"]

    for node in range(len(unit)):
        level = int(-np.log(1 - rng.random()) * ml)
        index["levels"].append(level)
        while len(graph) <= level:
            graph.append({})

        for layer in range(level + 1):
            existing = list(graph[layer].keys())
            graph[layer][node] = []
            if not existing:
                continue
            # exhaustive neighbor selection: the M closest nodes already on this layer
            scores = unit[existing] @ unit[node]
            for j in np.argsort(-scores)[:M]:
                other = existing[j]
                graph[layer][node].append(other)
                # links go both ways so old nodes can reach new ones.
                # shortcut: no degree pruning, early nodes collect many links; prune for big data
                graph[layer][other].append(node)

        if index["entry"] is None or level > index["levels"][index["entry"]]:
            index["entry"] = node
    return index


def search_layer(index, query, entry_points, ef, layer):
    # Best-first search on one layer. Returns up to ef (score, node), best first.
    unit = index["vectors"]
    visited = set(entry_points)
    candidates = []  # max-heap by score (stored negative): nodes to expand
    results = []     # min-heap by score: best ef found so far
    for node in entry_points:
        score = float(unit[node] @ query)
        heapq.heappush(candidates, (-score, node))
        heapq.heappush(results, (score, node))

    while candidates:
        neg_score, node = heapq.heappop(candidates)
        # stop when the best unexpanded node is worse than our worst kept result
        if len(results) >= ef and -neg_score < results[0][0]:
            break
        for other in index["graph"][layer][node]:
            if other in visited:
                continue
            visited.add(other)
            score = float(unit[other] @ query)
            if len(results) < ef or score > results[0][0]:
                heapq.heappush(candidates, (-score, other))
                heapq.heappush(results, (score, other))
                if len(results) > ef:
                    heapq.heappop(results)
    return sorted(results, reverse=True), len(visited)


def hnsw_search(index, query, k, ef=50, trace=None):
    # Greedy walk down the upper layers, then a wide search (ef) on layer 0.
    if trace is None:
        trace = []
    query = query / np.linalg.norm(query)
    current = index["entry"]
    top = len(index["graph"]) - 1
    trace.append("entry point: node %d (top layer %d)" % (current, top))

    for layer in range(top, 0, -1):
        best, visited = search_layer(index, query, [current], 1, layer)
        trace.append("layer %d: node %d -> node %d (score %.4f, %d visited)"
                     % (layer, current, best[0][1], best[0][0], visited))
        current = best[0][1]

    found, visited = search_layer(index, query, [current], max(ef, k), 0)
    results = [(node, score) for score, node in found[:k]]
    trace.append("layer 0: start node %d, ef=%d, %d visited" % (current, max(ef, k), visited))
    trace.append("final candidates: %s" % [node for node, _ in results])
    return results
