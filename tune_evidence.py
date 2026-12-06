# Tune the evidence rule on questions that are NOT in rag_questions.json.
# Prints the top score of each question and how many questions each threshold accepts.
import chunking
import embeddings
import rag

ANSWERABLE = [
    "How does an LSM tree handle writes?",
    "Why should SQL queries use parameters instead of string formatting?",
    "What is the purpose of TLS for database connections?",
    "How does the Clock replacement policy work?",
    "What kind of data does an R-tree index?",
    "How does the optimizer use selectivity to choose an access path?",
]
UNRELATED = [
    "What is the best recipe for chocolate cake?",
    "Who painted the Mona Lisa?",
    "How do I train a neural network for image classification?",
    "What is the capital city of Australia?",
    "How tall is Mount Everest?",
    "Which planets in the solar system have rings?",
]

model = embeddings.load_model()
chunks = chunking.load_chunks("course_repo", 100, 20)
index = rag.build_index(chunks, model)

# best score among the top 5 chunks that share a question word (rule 2), per question
best = {}
for group, questions in [("answerable", ANSWERABLE), ("unrelated", UNRELATED)]:
    for q in questions:
        hits = rag.retrieve(index, embeddings.embed_query(model, q), 5)
        overlap_scores = [h["score"] for h in hits if rag.passes_evidence_rule(q, h, 0.0, 1)]
        best[q] = max(overlap_scores) if overlap_scores else 0.0
        print("%-10s top=%.4f top_with_overlap=%.4f  %s" % (group, hits[0]["score"], best[q], q))

print()
for threshold in [0.55, 0.60, 0.65, 0.70]:
    kept = sum(1 for q in ANSWERABLE if best[q] >= threshold)
    leaked = sum(1 for q in UNRELATED if best[q] >= threshold)
    print("threshold %.2f: answerable kept %d/6, unrelated accepted %d/6" % (threshold, kept, leaked))
