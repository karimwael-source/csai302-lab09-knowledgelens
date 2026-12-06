# RAG pipeline: retrieve chunks, check evidence, build prompt, extract a cited answer.
import re

import numpy as np

import embeddings
import hnsw
import search

# Evidence rule defaults (tuned with tune_evidence.py on non-evaluation questions)
MIN_SCORE = 0.65
MIN_OVERLAP = 1

STOPWORDS = set("""a an and are as at be by can do does for from how i if in is it its
of on or that the this to was what when where which who why will with you your
about after before between into than then there these they those use used using
should would could has have had not no yes all any each more most other some such
only also over under same both""".split())


def build_index(chunks, model, M=16, seed=42):
    vectors = embeddings.embed_chunks(model, chunks)
    return {"chunks": chunks, "vectors": vectors, "hnsw": hnsw.build_hnsw(vectors, M, seed)}


def retrieve(index, query_vector, k, method="exact", ef=50, trace=None):
    if method == "exact":
        found = search.exact_knn(index["vectors"], query_vector, k)
    elif method == "hnsw":
        found = hnsw.hnsw_search(index["hnsw"], query_vector, k, ef, trace)
    else:
        raise ValueError("method must be 'exact' or 'hnsw'")
    hits = []
    for rank, (i, score) in enumerate(found, start=1):
        chunk = index["chunks"][i]
        hits.append({"rank": rank, "id": chunk["id"], "source": chunk["source"],
                     "heading": chunk["heading"], "text": chunk["text"], "score": score})
    return hits


def content_words(text):
    # lowercase words of 3+ letters that are not stopwords, cut to 5 letters
    # so "transactions"/"transaction" and "committed"/"commit" match
    words = re.findall(r"[a-z0-9]+", text.lower())
    return set(w[:5] for w in words if len(w) >= 3 and w not in STOPWORDS)


def passes_evidence_rule(question, hit, min_score, min_overlap):
    # rule 1: cosine score high enough; rule 2: shares question words with the chunk
    shared = content_words(question) & content_words(hit["heading"] + " " + hit["text"])
    hit["shared_words"] = sorted(shared)
    return hit["score"] >= min_score and len(shared) >= min_overlap


def build_prompt(question, hits):
    lines = ["Answer the question using ONLY the numbered evidence below.",
             "Cite every fact with its evidence number, like [1].",
             "If the evidence does not answer the question, reply: insufficient evidence.",
             "", "Evidence:"]
    for n, hit in enumerate(hits, start=1):
        lines.append("[%d] (%s | %s) %s" % (n, hit["id"], hit["heading"], hit["text"]))
    lines += ["", "Question: " + question, "Answer:"]
    return "\n".join(lines)


def split_sentences(text):
    # drop Markdown emphasis/code marks, then split after . ! ? and before list items
    text = re.sub(r"[*`]", "", text)
    parts = re.split(r"(?<=[.!?])\s+|\s+(?=- |\d+\. )", text)
    # keep real sentences: 5+ words and not a Markdown table row
    return [p.strip(" -") for p in parts if len(p.split()) >= 5 and p.count("|") < 2]


def extractive_answer(model, query_vector, hits, usable, max_sentences=3):
    # take the best sentence of each usable chunk, keep the top ones, cite each
    best = []
    for n, hit in enumerate(hits, start=1):
        if not usable[n - 1]:
            continue
        sentences = split_sentences(hit["text"])
        if not sentences:
            continue
        vectors = model.encode(sentences, normalize_embeddings=True)
        scores = vectors @ query_vector
        j = int(np.argmax(scores))
        best.append((float(scores[j]), n, sentences[j]))
    best.sort(reverse=True)
    best = best[:max_sentences]
    answer = " ".join("%s [%d]" % (sentence, n) for _, n, sentence in best)
    citations = [{"number": n, "id": hits[n - 1]["id"], "source": hits[n - 1]["source"]}
                 for _, n, _ in best]
    return answer, citations


def answer_question(index, model, question, k=5, method="exact", ef=50,
                    min_score=MIN_SCORE, min_overlap=MIN_OVERLAP, show_prompt=False):
    result = {"question": question, "method": method, "k": k, "hits": [], "trace": [],
              "prompt": "", "usable": [], "answer": "", "citations": []}
    query_vector = embeddings.embed_query(model, question)
    if query_vector is None:
        result["status"] = "insufficient_evidence"
        result["answer"] = "Insufficient evidence: the question has no usable embedding."
        return result

    result["hits"] = retrieve(index, query_vector, k, method, ef, result["trace"])
    result["usable"] = [passes_evidence_rule(question, h, min_score, min_overlap) for h in result["hits"]]
    result["prompt"] = build_prompt(question, result["hits"])
    if show_prompt:
        print(result["prompt"])  # debug: full prompt before the answer is generated

    if not any(result["usable"]):
        result["status"] = "insufficient_evidence"
        result["answer"] = ("Insufficient evidence: no retrieved passage has score >= %.2f "
                            "and at least %d shared question word(s)." % (min_score, min_overlap))
        return result

    result["answer"], result["citations"] = extractive_answer(
        model, query_vector, result["hits"], result["usable"])
    result["status"] = "answered" if result["citations"] else "insufficient_evidence"
    if not result["citations"]:
        result["answer"] = "Insufficient evidence: usable passages had no full sentences."
    return result
