# Exact cosine k-nearest-neighbor search with NumPy.
import numpy as np


def cosine_scores(vectors, query):
    # cosine = dot product divided by both lengths
    norms = np.linalg.norm(vectors, axis=1) * np.linalg.norm(query)
    return (vectors @ query) / norms


def exact_knn(vectors, query, k):
    # Compare the query with every stored vector and keep the k best.
    scores = cosine_scores(vectors, query)
    order = np.argsort(-scores, kind="stable")[:k]
    return [(int(i), float(scores[i])) for i in order]
