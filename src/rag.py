"""Part D: chunking, cosine similarity, a plain-file vector store, retrieval and a keyword baseline."""
import functools
import json
import os
import re

import numpy as np

from src.text import STOP_WORDS, clean_text, embed_texts

POLICY_PATH = "data/raw/policies.md"
STORE_PATH = "data/processed/policy_store.jsonl"
FIXED_SIZE = 200
_HEADING = re.compile(r"^## (P\d{2}) - (.+)$", re.M)


def read_policies(path=POLICY_PATH):
    with open(path, encoding="utf-8") as f:
        return f.read()


# ---------------------------------------------------------------- chunkers
def section_spans(text):
    """{policy_id: (start, end)} character range of every '## Pxx' section in the handbook text."""
    ms = list(_HEADING.finditer(text))
    return {m.group(1): (m.start(), ms[i + 1].start() if i + 1 < len(ms) else len(text)) for i, m in enumerate(ms)}


def section_chunks(text):
    """One chunk per policy section: {'id': 'P01', 'text': 'P01 - Title. body'}."""
    out = []
    for m, (pid, (a, b)) in zip(_HEADING.finditer(text), section_spans(text).items()):
        body = " ".join(text[m.end():b].split())
        out.append({"id": pid, "text": f"{pid} - {m.group(2).strip()}. {body}"})
    return out


def fixed_chunks(text, size=FIXED_SIZE):
    """Cut the whole handbook text into consecutive pieces of `size` characters (the last may be shorter)."""
    return [{"id": f"F{i // size:02d}", "text": text[i:i + size], "start": i, "end": min(i + size, len(text))}
            for i in range(0, len(text), size)]


def overlapping_policies(chunk, spans):
    return [pid for pid, (a, b) in spans.items() if chunk["start"] < b and chunk["end"] > a]


# ---------------------------------------------------------------- similarity
def cosine_sim(a, b):
    """Cosine similarity from the dot product and the vector magnitudes."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    denom = np.sqrt(np.dot(a, a)) * np.sqrt(np.dot(b, b))
    return float(np.dot(a, b) / denom) if denom else 0.0


# ---------------------------------------------------------------- store
def build_store(chunks):
    """Embed chunks -> store dict {'ids', 'texts', 'vectors'} (vectors: n x 384)."""
    vecs = embed_texts([c["text"] for c in chunks])
    assert vecs.shape[1] == 384
    return {"ids": [c["id"] for c in chunks], "texts": [c["text"] for c in chunks], "vectors": vecs}


def save_store(store, path=STORE_PATH):
    """Plain JSON-lines file: one entry per line with chunk_id, text and vector."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for cid, t, v in zip(store["ids"], store["texts"], store["vectors"]):
            f.write(json.dumps({"chunk_id": cid, "text": t, "vector": [float(x) for x in v]}) + "\n")


def load_store(path=STORE_PATH):
    ids, texts, vecs = [], [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            ids.append(r["chunk_id"]); texts.append(r["text"]); vecs.append(r["vector"])
    return {"ids": ids, "texts": texts, "vectors": np.array(vecs, dtype=np.float32)}


@functools.lru_cache(maxsize=None)
def default_store():
    """The persisted section-chunk store; built from policies.md if the file does not exist yet."""
    if not os.path.exists(STORE_PATH):
        save_store(build_store(section_chunks(read_policies())))
    return load_store(STORE_PATH)


def retrieve(query, k=3, store=None):
    """Top-k chunks by cosine similarity: [{'chunk_id', 'text', 'score'}], best first."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    store = default_store() if store is None else store
    q = embed_texts([query])[0]
    scores = [cosine_sim(q, v) for v in store["vectors"]]
    order = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
    return [{"chunk_id": store["ids"][i], "text": store["texts"][i], "score": scores[i]} for i in order]


# ---------------------------------------------------------------- keyword baseline
def query_words(query):
    return {w for w in clean_text(query) if w not in STOP_WORDS and len(w) > 1}


def keyword_retrieve(query, chunks, k=3):
    """Score = number of distinct query words (lowercase, stop words removed) found in the chunk.
    Chunks with score 0 are not returned; ties keep handbook order."""
    qw = query_words(query)
    scored = [(len(qw & set(clean_text(c["text"]))), i) for i, c in enumerate(chunks)]
    scored = [s for s in sorted(scored, key=lambda s: (-s[0], s[1])) if s[0] > 0][:k]
    return [{"chunk_id": chunks[i]["id"], "text": chunks[i]["text"], "score": s} for s, i in scored]
