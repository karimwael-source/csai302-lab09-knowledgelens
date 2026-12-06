# Run the five RAG questions plus the k and chunking comparisons.
# Same embedding model and search method (exact) for every run. Results also go to rag_results.json.
import json
import sys

import chunking
import embeddings
import rag
import search

sys.stdout.reconfigure(encoding="utf-8")  # guide text has symbols cp1252 cannot print
METHOD = "exact"
COMPARE_ID = "Q1"  # answerable question used for the k and chunking comparisons

with open("rag_questions.json", encoding="utf-8") as f:
    questions = json.load(f)

model = embeddings.load_model()
indexes = {}
for size, overlap in [(100, 20), (200, 40)]:
    chunks = chunking.load_chunks("course_repo", size, overlap)
    lengths, limit = embeddings.token_lengths(model, chunks)
    print("chunks %d/%d: %d chunks, max %d tokens, %d over the %d-token limit (truncated)"
          % (size, overlap, len(chunks), max(lengths), sum(1 for n in lengths if n > limit), limit))
    indexes[(size, overlap)] = rag.build_index(chunks, model)


def expected_ranks(q, index):
    # rank of the best chunk from each expected source in the FULL exact ranking,
    # to tell "just outside top k" apart from "not found at all"
    query_vector = embeddings.embed_query(model, q["question"])
    ranking = search.exact_knn(index["vectors"], query_vector, len(index["chunks"]))
    ranks = {}
    for rank, (i, score) in enumerate(ranking, start=1):
        source = index["chunks"][i]["source"]
        if source in q["expected_sources"] and source not in ranks:
            ranks[source] = [rank, round(score, 4), index["chunks"][i]["id"]]
    return ranks


def run(q, size, overlap, k):
    result = rag.answer_question(indexes[(size, overlap)], model, q["question"], k, METHOD)
    cited_sources = sorted(set(c["source"] for c in result["citations"]))
    retrieved_sources = [h["source"] for h in result["hits"]]
    row = {
        "id": q["id"], "type": q["type"], "chunking": "%d/%d" % (size, overlap), "k": k,
        "question": q["question"], "expected_sources": q["expected_sources"],
        "status": result["status"],
        "retrieved": [{"rank": h["rank"], "id": h["id"], "score": round(h["score"], 4), "usable": ok}
                      for h, ok in zip(result["hits"], result["usable"])],
        "expected_retrieved": [s for s in q["expected_sources"] if s in retrieved_sources],
        "answer": result["answer"],
        "citations": [c["id"] for c in result["citations"]],
        "expected_cited": [s for s in q["expected_sources"] if s in cited_sources],
        "expected_best_rank": expected_ranks(q, indexes[(size, overlap)]),
    }
    print("\n=== %s (%s) | chunks %s | k=%d | %s ===" % (row["id"], row["type"], row["chunking"], k, METHOD))
    print("Q: " + row["question"])
    print("expected sources: %s" % (row["expected_sources"] or "none (unsupported)"))
    for r in row["retrieved"]:
        print("  [%d] %.4f %s %s" % (r["rank"], r["score"], "PASS" if r["usable"] else "fail", r["id"]))
    print("status: " + row["status"])
    print("answer: " + row["answer"])
    print("citations: %s" % row["citations"])
    print("expected sources retrieved: %s | cited: %s" % (row["expected_retrieved"], row["expected_cited"]))
    print("best rank of each expected source (full ranking): %s" % row["expected_best_rank"])
    return row


rows = []
print("##### Five evaluation questions (chunks 100/20, k=5) #####")
for q in questions:
    rows.append(run(q, 100, 20, 5))

compare = [q for q in questions if q["id"] == COMPARE_ID][0]
print("\n##### k comparison on %s (chunks 100/20) #####" % COMPARE_ID)
for k in [2, 5]:
    rows.append(run(compare, 100, 20, k))
print("\n##### chunking comparison on %s (k=5) #####" % COMPARE_ID)
for size, overlap in [(100, 20), (200, 40)]:
    rows.append(run(compare, size, overlap, 5))

with open("rag_results.json", "w", encoding="utf-8") as f:
    json.dump(rows, f, indent=2, ensure_ascii=False)
print("\nsaved %d runs to rag_results.json" % len(rows))
