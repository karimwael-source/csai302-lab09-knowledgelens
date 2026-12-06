# Turn chunks and questions into normalized vectors with BGE-small.
from sentence_transformers import SentenceTransformer
from transformers.utils import logging as transformers_logging

MODEL_NAME = "BAAI/bge-small-en-v1.5"
# BGE model card: short retrieval queries work better with this instruction
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def load_model():
    # hide the weight-loading progress bar and warnings in CLI output
    transformers_logging.set_verbosity_error()
    transformers_logging.disable_progress_bar()
    return SentenceTransformer(MODEL_NAME)


def chunk_input(chunk):
    # the heading gives the chunk its topic, so it is embedded with the text
    return chunk["heading"] + "\n" + chunk["text"]


def embed_chunks(model, chunks):
    texts = [chunk_input(c) for c in chunks]
    return model.encode(texts, normalize_embeddings=True)


def embed_query(model, question):
    # a question with no letters or digits has no usable embedding
    if not any(ch.isalnum() for ch in question):
        return None
    return model.encode(QUERY_PREFIX + question, normalize_embeddings=True)


def token_lengths(model, chunks):
    # token count per chunk (with [CLS]/[SEP]); above the limit gets truncated
    lengths = []
    for c in chunks:
        lengths.append(len(model.tokenizer(chunk_input(c))["input_ids"]))
    return lengths, model.max_seq_length
