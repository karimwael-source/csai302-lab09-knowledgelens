# KnowledgeLens: Report

Every number, trace and answer below comes from the runs saved in `benchmark_output.txt`, `rag_eval_output.txt`, `rag_results.json` and `tune_output.txt`.

## 1. Design choices

**Corpus and chunking.** The corpus is the 19 Markdown files under `labs/lab02` to `labs/lab08` of the course repository at commit `277562d`. Each file is first split into sections at its Markdown headings. Lines that start with `#` inside fenced code blocks are shell or Python comments, so they are not treated as headings. Each section is then cut into windows of `size` words that move forward by `size - overlap` words, so neighbouring chunks share `overlap` words and a sentence on a boundary appears in both. A chunk never crosses a heading, which keeps each chunk on one topic and lets it carry its section heading as metadata. Chunk ids are the source path plus a counter (for example `labs/lab08/README.md#14`), and files are read in sorted order, so ids are stable between runs. Sections with no words produce no chunk. With 100 words and 20 overlap the corpus gives 309 chunks; with 200/40 it gives 196.

**Embeddings.** Chunks and questions are embedded with `BAAI/bge-small-en-v1.5` (384 dimensions, vectors normalized). A chunk is embedded together with its heading, because a short chunk often only makes sense with its heading. Questions get the retrieval instruction recommended on the BGE model card ("Represent this sentence for searching relevant passages: "); chunks do not. The model reads at most 512 tokens. Counting tokens with the model's own tokenizer showed that no chunk is truncated at 100/20 (largest: 366 tokens), while at 200/40 two of the 196 chunks are longer than the limit (largest: 583 tokens). For those two chunks, the text after token 512 has no effect on their vectors. A question with no letters or digits has no usable embedding, and the pipeline stops there with an insufficient-evidence answer.

**Exact search.** Cosine similarity is the dot product divided by both vector lengths. Exact k-NN computes it between the query and every stored vector in one NumPy matrix product, sorts, and returns the best k indices with their scores. It is always correct and costs O(N·d) per query, which makes it the reference for measuring HNSW recall.

**Simplified HNSW.** Each vector gets a random maximum level `floor(-ln(U) / ln(M))` from a seeded generator, so about 1/M of the nodes reach layer 1, 1/M² reach layer 2, and so on. Every node is in layer 0. When a node is inserted, it is compared with every node already on each of its layers and linked to the M closest; this exhaustive selection is allowed by the assignment. Links are added in both directions. Without the reverse link, older nodes (including the entry point, which is usually an early node) could never reach newer ones. The entry point is the node with the highest level. A query walks the upper layers greedily (a candidate list of size 1). At layer 0 it runs a best-first search with a visited set, a max-heap of candidates to expand and a min-heap of the best ef results found so far. The search stops when the best unexpanded candidate is worse than the worst kept result. Compared with production HNSW there is no neighbour pruning and no selection heuristic, so early nodes collect more links than M (in a 1000-vector, 32-dimensional test graph with M = 16, the layer-0 degree was 31.7 on average but reached 93).

**Evidence rule.** A retrieved chunk counts as evidence only if two checks pass: its cosine score is at least `--min-score` (default 0.65), and it shares at least `--min-overlap` (default 1) content word with the question. Content words are lower-case words of three or more letters that are not stopwords, cut to their first five letters so that "transactions" matches "transaction". If no retrieved chunk passes, the answer is "Insufficient evidence". The threshold was tuned with `tune_evidence.py` on 12 questions that are not among the five evaluation questions: six answerable questions about other topics (LSM trees, SQL parameters, TLS, Clock, R-trees, selectivity) and six unrelated ones. The answerable questions had top scores from 0.7233 to 0.8325. The highest unrelated score was 0.5878, for "How do I train a neural network for image classification?", which also shared a content word with that chunk, so only the threshold rejected it. Thresholds of 0.60, 0.65 and 0.70 all kept 6/6 answerable and accepted 0/6 unrelated questions; 0.65 sits in the middle of the gap. The word-overlap check alone rejected three of the unrelated questions (cake, Australia, Everest) at any threshold.

This rule only filters out passages that are clearly off topic. It cannot prove that a passage supports an answer, and it cannot detect a false premise: a misleading question about a real topic uses the corpus vocabulary and scores high. Q5 below shows this.

**Prompt and answer.** The prompt lists the rules (answer only from the numbered evidence, cite each fact as `[n]`, reply "insufficient evidence" otherwise), then every retrieved chunk numbered with its id and heading, then the question. `--debug` prints it before the answer is generated. Answers are extractive and offline: for every chunk that passed the evidence rule, the chunk is split into sentences (Markdown emphasis removed, table rows and fragments under five words dropped), each sentence is embedded, and the sentence closest to the question is kept. The best three of these are joined, each followed by the number of the chunk it came from. Citations are taken from the retrieved list itself, so every cited id is a real retrieved chunk; a test checks this. The prompt is what a language model would receive. The extractive method uses the same numbered context but does not read the instructions.

**Diagnostics.** `--diagnose` prints the method, the HNSW trace, every retrieved chunk with its score, PASS/fail and shared words, the prompt, the answer and its citations, and a two-line verdict (how many chunks passed retrieval, and the generation status). If the right source is missing or fails, the failure is in retrieval; if it passes and the answer is still wrong, the failure is in generation. `evaluate_rag.py` also prints where the best chunk of each expected source ranks in the full exact ranking, which separates "just outside k" from "not found".

## 2. Vector search benchmark

`benchmark.py` uses 1000 random normalized 32-dimensional vectors and 10 queries from seed 7, k = 10 and M = 16. Recall@10 is measured against exact search. Each query is timed 20 times after one untimed warm-up and the mean is reported. The HNSW graph took 0.08 s to build and has 3 layers with 1000, 61 and 3 nodes.

| Method | ef | Mean recall@10 | Mean query time (ms) |
|---|---|---|---|
| Exact | – | 1.000 | 0.1283 |
| HNSW | 10 | 0.870 | 0.6220 |
| HNSW | 50 | 1.000 | 1.4067 |

A second run gave the same recalls and times of 0.1076, 0.4951 and 1.1474 ms, so the order is stable even though absolute times vary by about 20%.

Raising ef from 10 to 50 keeps five times more candidates at layer 0. The search explores more of the graph before it stops, which closes the recall gap (0.870 to 1.000) and costs about 2.3 times the query time. That is the usual HNSW trade-off: ef sets how much accuracy you buy with search time.

At this size HNSW is slower than exact search. Exact search over 1000 × 32 numbers is one matrix product running in compiled NumPy code. HNSW scores nodes one at a time in Python and maintains heaps and a set, and the trace below shows it visited 270 of the 1000 nodes even at ef = 10. HNSW pays off when N is large: exact search grows linearly with N, while the number of nodes HNSW visits grows roughly with log N. A thousand vectors is far too few for that to show, especially against vectorized code.

**HNSW trace (query 0, ef = 10):**

```
entry point: node 295 (top layer 2)
layer 2: node 295 -> node 800 (score 0.2382, 3 visited)
layer 1: node 800 -> node 527 (score 0.3349, 34 visited)
layer 0: start node 527, ef=10, 270 visited
final candidates: [925, 34, 626, 333, 685, 219, 201, 397, 402, 659]
exact top-10 for comparison: [925, 742, 34, 463, 626, 333, 685, 219, 201, 397]
```

The search enters at node 295, one of the 3 nodes on layer 2, takes one greedy step there, moves to a better node on layer 1, and then searches layer 0 from node 527. It found 8 of the 10 true neighbours; it missed 742 and 463 and returned 402 and 659 instead.

## 3. RAG evaluation

All runs use exact search, the same model, 100-word chunks with 20 words of overlap, k = 5 and the default evidence rule, unless stated otherwise. The expected sources were fixed in `rag_questions.json` before the experiment ran. "Supported" was judged by reading each cited sentence against the guide text.

### Q1 — direct factual

*What are the three passes that ARIES runs to recover after a crash?* Expected source: `labs/lab08/README.md`.

| Rank | Chunk | Score | Rule |
|---|---|---|---|
| 1 | labs/lab08/README.md#14 | 0.7702 | pass |
| 2 | labs/lab08/README.md#0 | 0.7320 | pass |
| 3 | labs/lab08/README.md#30 | 0.6815 | pass |
| 4 | labs/lab08/practice/STUDENT_TASK.md#14 | 0.6789 | pass |
| 5 | labs/lab08/practice/STUDENT_TASK.md#0 | 0.6597 | pass |

Answer: "MiniARIES.recover() runs three passes and returns a RecoveryReport. [1] Week 8 covers crash recovery. [2] recover() raises RuntimeError unless the system is crashed. [4]"

Evidence check: every sentence appears in the cited chunk, so nothing is invented. But the answer does not name the passes. The section "ARIES restart recovery" contains only that one sentence; the names Analysis, Redo and Undo are the headings of the next three sections, which became separate chunks (#15 onward) and were not retrieved. **Partly supported, incomplete.** The second and third sentences are true but off topic.

### Q2 — paraphrased

*Why does averaging a single attribute touch far fewer disk pages when every attribute is stored separately?* Expected source: `labs/lab02/README.md`. The question avoids the guide's words "column", "row store" and "AVG".

| Rank | Chunk | Score | Rule |
|---|---|---|---|
| 1 | labs/lab02/README.md#7 | 0.7049 | pass |
| 2 | labs/lab02/README.md#8 | 0.6945 | pass |
| 3 | labs/lab02/README.md#6 | 0.6940 | pass |
| 4 | labs/lab04/README.md#10 | 0.6923 | fail (no shared word) |
| 5 | labs/lab06/README.md#28 | 0.6822 | fail (no shared word) |

Answer: "per page, so the aggregate reads ~7× fewer pages in the column store (OLAP). [1] Each on-disk page grows by 28 bytes (12-byte nonce + 16-byte tag). [2] A row is 28 bytes → 146 rows per page. [3]"

Evidence check: the guide says a 28-byte row gives 146 rows per page, the 4-byte gpa column gives 1023 values per page, "so the aggregate reads ~7× fewer pages in the column store". Sentences [1] and [3] match this. Sentence [1] starts mid-sentence because the chunk boundary falls inside it. Sentence [2] is about page encryption and does not answer the question. **Supported**, with one irrelevant sentence. Semantic retrieval handled the paraphrase.

### Q3 — information from two passages

*What does RPO mean in the disaster recovery plan, and how does a transaction snapshot decide which row version a read returns?* Expected sources: `labs/lab08/disaster_recovery_plan.md` and `labs/lab07/README.md`.

| Rank | Chunk | Score | Rule |
|---|---|---|---|
| 1 | labs/lab08/disaster_recovery_plan.md#5 | 0.7652 | pass |
| 2 | labs/lab08/disaster_recovery_plan.md#4 | 0.7486 | pass |
| 3 | labs/lab08/practice/STUDENT_TASK.md#25 | 0.7328 | pass |
| 4 | labs/lab08/README.md#40 | 0.7258 | pass |
| 5 | labs/lab08/README.md#44 | 0.7163 | pass |

Answer: "What is the difference between RPO and RTO, and which design choices in the disaster recovery plan change each one? [5] [disaster_recovery_plan.md](disaster_recovery_plan.md) is a worked plan for a three-node PostgreSQL deployment … [4] each row; at least six failure scenarios with detection, response, and expected RPO/RTO … [3]" (shortened; the full text is in `rag_results.json`).

Evidence check: the guide defines RPO as "how much committed work we can afford to lose, measured in time", and lab07 says a read returns the latest committed version whose sequence is at most the saved snapshot. Neither statement is in the answer. The cited sentences are a discussion question, a file description and a task list. They exist in the cited chunks, but they answer nothing. **Not supported.** This is a retrieval failure, explained in Section 5.

### Q4 — unrelated

*How do I bake sourdough bread at home?* Expected: unsupported.

All five retrieved chunks failed the rule (top score 0.5377, `labs/lab08/practice/README.md#0`). Answer: "Insufficient evidence: no retrieved passage has score >= 0.65 and at least 1 shared question word(s)." No citations. **Correct abstention.**

### Q5 — misleading premise

*Why does ARIES skip the redo pass for transactions that committed before the crash?* The premise is false: the guide says redo "replays every UPDATE and every CLR, for winners and losers alike".

| Rank | Chunk | Score | Rule |
|---|---|---|---|
| 1 | labs/lab08/README.md#17 | 0.7219 | pass |
| 2 | labs/lab08/README.md#0 | 0.6983 | pass |
| 3 | labs/lab08/README.md#38 | 0.6961 | pass |
| 4 | labs/lab08/README.md#28 | 0.6935 | pass |
| 5 | labs/lab08/README.md#39 | 0.6906 | pass |

Answer: "redo done at <LSN>, then checkpoint starting: end-of-recovery: PostgreSQL takes a checkpoint as soon as recovery finishes, so the next crash does not have to replay the same WAL. [5] The server log shows the same redo pass as the model: [3] Redo starts at redo_lsn = min(rec_lsn) over the DPT, which can be earlier than the checkpoint. [1]"

Evidence check: each sentence is true and appears in its cited chunk, but the answer does not reject the premise. Chunk [1], ranked first, contains the very sentence that contradicts the question ("for winners and losers alike"), but the extractor chose the sentence before it. **Not supported as an answer to the question.** The system should have rejected the premise.

### Summary

| Q | Type | Expected source retrieved | Expected source cited | Status | Supported |
|---|---|---|---|---|---|
| Q1 | direct | yes (rank 1) | yes | answered | partly |
| Q2 | paraphrased | yes (rank 1) | yes | answered | yes |
| Q3 | two passages | DR plan yes, lab07 no (rank 6) | no | answered | no |
| Q4 | unrelated | – | – | insufficient evidence | correct |
| Q5 | false premise | yes (rank 1) | yes | answered | no (premise accepted) |

## 4. k and chunk-size comparisons (Q1)

Q1 was chosen for the comparisons before any results were seen. Exact search and the same model were used throughout.

| Setting | Top chunks (score) | Answer |
|---|---|---|
| 100/20, k = 2 | README#14 (0.7702), README#0 (0.7320) | the first two sentences of the k = 5 answer |
| 100/20, k = 5 | as in Section 3 | adds "recover() raises RuntimeError unless the system is crashed. [4]" |
| 200/40, k = 5 | README#8 (0.7702), README#0 (0.7320), STUDENT_TASK#7 (0.6842), README#18 (0.6756), STUDENT_TASK#0 (0.6560) | same three sentences as 100/20, k = 5 |

Going from k = 2 to k = 5 did not bring in the missing pass names. It only added one more true but irrelevant sentence, so for this question a larger k added noise, not evidence. Changing the chunk size changed nothing at the top: the best chunk comes from a one-sentence section of 8 words, which is a whole chunk under both settings and gets the identical score of 0.7702. Only ranks 3 to 5 moved. Chunk size matters for text inside long sections. Here, chunking by section decided the chunk boundaries before the size limit ever applied.

## 5. Failure analysis: Q3

Q3 asks about two unrelated topics in one sentence. The pipeline embeds the whole question as one vector, which ends up somewhere between the two meanings. The RPO half matches the disaster recovery chunks more strongly, so those and other Lab 8 chunks fill all five places. The best lab07 chunk ranks 6th with 0.7085, just below the fifth result (0.7163). When the snapshot half is asked on its own, `labs/lab07/README.md#1` comes first with 0.842 (measured during the analysis with the same index). So the information was in the index and the retriever could find it. It lost because one vector had to stand for two questions. Generation then did what it could with Lab 8 chunks: every sentence it picked mentions RPO, but none defines it.

The diagnostic output shows this is a retrieval failure, not a generation failure: the lab07 source is missing from the ranked list, while the rank-6 line in `evaluate_rag.py` shows it was close. Splitting compound questions into sub-queries, or retrieving a few more chunks per question, would likely fix this case. Neither was added, so that the evaluation stays as it was planned.

## 6. Limitations

- The evidence rule is a relevance filter, not a support check. A high cosine score and a shared word say the chunk is on topic, not that it states the answer. Q5 passed the rule with five chunks while its premise is false, and Q3 passed with chunks that do not answer it.
- The extractive answerer picks the sentence most similar to the question. It cannot combine facts, cannot reject a premise, and cannot tell a statement from a question copied out of a discussion list (Q3).
- Chunking by section keeps topics clean but splits lists whose items are headings (Q1) and produces some very short chunks (the smallest has 2 words). Word windows also cut sentences at chunk boundaries (Q2).
- Two chunks are truncated at 200/40. The tuning set has only 12 questions, so the 0.65 threshold is a reasonable value, not a well-estimated one.
- HNSW has no neighbour pruning and is slower than exact search at the sizes used here. The benchmark uses random vectors, which are harder for HNSW than real embeddings with cluster structure.
- The corpus is embedded again at every start (about 20 s on a CPU), because persistence was not required.
