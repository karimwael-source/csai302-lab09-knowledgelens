# KnowledgeLens command-line app: ask a question about the CSAI302 lab guides.
import argparse
import sys

import chunking
import embeddings
import rag

parser = argparse.ArgumentParser(description="Semantic search + extractive RAG over CSAI302 labs 02-08")
parser.add_argument("question")
parser.add_argument("--method", choices=["exact", "hnsw"], default="exact")
parser.add_argument("-k", type=int, default=5, help="number of chunks to retrieve")
parser.add_argument("--chunk-size", type=int, default=100, help="words per chunk")
parser.add_argument("--overlap", type=int, default=20, help="words shared by neighbor chunks")
parser.add_argument("--min-score", type=float, default=rag.MIN_SCORE, help="evidence rule: minimum cosine")
parser.add_argument("--min-overlap", type=int, default=rag.MIN_OVERLAP,
                    help="evidence rule: question words a chunk must share (0 = off)")
parser.add_argument("--M", type=int, default=16, help="HNSW neighbors per node")
parser.add_argument("--ef", type=int, default=50, help="HNSW candidate list size at layer 0")
parser.add_argument("--repo", default="course_repo", help="path to the cloned course repository")
parser.add_argument("--debug", action="store_true", help="print the full prompt before the answer")
parser.add_argument("--diagnose", action="store_true", help="print retrieval, prompt, answer and citations")
args = parser.parse_args()
sys.stdout.reconfigure(encoding="utf-8")  # guides contain symbols like → that Windows cp1252 cannot print

model = embeddings.load_model()
chunks = chunking.load_chunks(args.repo, args.chunk_size, args.overlap)
if not chunks:
    raise SystemExit("No chunks found. Clone the course repo into %s first (see README)." % args.repo)
index = rag.build_index(chunks, model, M=args.M)

result = rag.answer_question(index, model, args.question, args.k, args.method, args.ef,
                             args.min_score, args.min_overlap, show_prompt=args.debug)

if args.diagnose:
    print("=== DIAGNOSTIC ===")
    print("search method: %s  k=%d  chunks indexed=%d  (chunk %d words, overlap %d)"
          % (args.method, args.k, len(chunks), args.chunk_size, args.overlap))
    if args.method == "hnsw":
        print("HNSW M=%d ef=%d trace:" % (args.M, args.ef))
        for line in result["trace"]:
            print("  " + line)
    print("evidence rule: score >= %.2f and >= %d shared question word(s)" % (args.min_score, args.min_overlap))
    print("--- ranked retrieval ---")
    for hit, ok in zip(result["hits"], result["usable"]):
        print("[%d] %.4f %s %s | %s | shared=%s"
              % (hit["rank"], hit["score"], "PASS" if ok else "fail", hit["id"],
                 hit["heading"][:60], hit.get("shared_words", [])))
    if not result["hits"]:
        print("(no retrieval: question has no usable embedding)")
    print("--- prompt ---")
    print(result["prompt"])
    print("--- verdict ---")
    passed = sum(result["usable"])
    print("retrieval: %d of %d chunks passed the evidence rule" % (passed, len(result["hits"])))
    print("generation: status=%s, %d citation(s)" % (result["status"], len(result["citations"])))

print("=== ANSWER ===")
print(result["answer"])
if result["citations"]:
    print("Sources:")
    for c in result["citations"]:
        print("  [%d] %s  (%s)" % (c["number"], c["id"], c["source"]))
