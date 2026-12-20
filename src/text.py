"""Part C: ticket text cleaning, TF-IDF helper, sentence embeddings and ticket classification."""
import functools
import math
import re
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

CATEGORIES = ["app_or_account", "food_quality", "late_delivery", "payment_failure", "refund_status",
              "wrong_or_missing_item"]
EMBED_MODEL = "all-MiniLM-L6-v2"
EMBED_DIM = 384
CHOSEN_CLASSIFIER = "mlp"  # set by src/train_text.py ("tfidf" or "mlp")
TFIDF_PATH = "models/ticket_tfidf_v1.pkl"
MLP_PATH = "models/ticket_mlp_v1.pt"

# scikit-learn's English stop-word list, but negations stay: "not received" differs from "received".
KEEP_WORDS = {"not", "no", "never", "cannot", "nothing", "nobody", "none"}
STOP_WORDS = frozenset(ENGLISH_STOP_WORDS) - KEEP_WORDS

_ORDER_REF = re.compile(r"(?:\border\s+)?#?\bord\d+\b")
_URL = re.compile(r"https?://\S+|www\.\S+")
_MENTION = re.compile(r"@\w+")
_HASHTAG = re.compile(r"#\w+")
_NON_LETTER = re.compile(r"[^a-z\s]")


def clean_text(s):
    """Lowercase; drop order references, web addresses, @mentions, #hashtags; drop punctuation and digits;
    return the list of word tokens."""
    s = str(s).lower()
    s = _ORDER_REF.sub(" ", s)
    s = _URL.sub(" ", s)
    s = _MENTION.sub(" ", s)
    s = _HASHTAG.sub(" ", s)
    s = s.replace("'", "").replace("\u2019", "")
    s = _NON_LETTER.sub(" ", s)
    return s.split()


@functools.lru_cache(maxsize=None)
def _stem(word):
    return _stemmer().stem(word)


@functools.lru_cache(maxsize=None)
def _stemmer():
    from nltk.stem import PorterStemmer
    return PorterStemmer()


def preprocess(s):
    """clean_text, then remove stop words and one-letter tokens, then Porter-stem. Returns a list of tokens."""
    return [_stem(w) for w in clean_text(s) if w not in STOP_WORDS and len(w) > 1]


def light_clean(s):
    """Light cleaning for sentence embeddings: clean_text tokens joined back into a sentence (no stemming,
    no stop-word removal, so the sentence model still sees natural language)."""
    return " ".join(clean_text(s))


# ------------------------------------------------------------------ TF-IDF by hand
def _tokens(doc):
    return doc.split() if isinstance(doc, str) else list(doc)


def tfidf_manual_steps(corpus, doc_index, term):
    """All intermediate numbers of the manual TF-IDF: tf = count/len(doc); idf = ln(N / df)."""
    docs = [_tokens(d) for d in corpus]
    doc = docs[doc_index]
    count, total = doc.count(term), len(doc)
    n_docs = len(docs)
    df = sum(1 for d in docs if term in d)
    tf = count / total if total else 0.0
    idf = math.log(n_docs / df) if df else 0.0     # a term absent from the corpus scores 0
    return {"count": count, "doc_len": total, "tf": tf, "n_docs": n_docs, "df": df, "idf": idf, "tfidf": tf * idf}


def tfidf_manual(corpus, doc_index, term):
    """TF-IDF of `term` in corpus[doc_index]: (count/total terms) x ln(total docs / docs containing term)."""
    return tfidf_manual_steps(corpus, doc_index, term)["tfidf"]


# ------------------------------------------------------------------ embeddings (reused by Parts D and E)
@functools.lru_cache(maxsize=None)
def get_encoder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED_MODEL)


def embed_texts(texts, batch_size=64):
    """Encode texts with all-MiniLM-L6-v2 -> float32 array (n, 384)."""
    arr = get_encoder().encode(list(texts), batch_size=batch_size, convert_to_numpy=True, show_progress_bar=False)
    assert arr.ndim == 2 and arr.shape[1] == EMBED_DIM, f"expected {EMBED_DIM} columns, got {arr.shape}"
    return arr.astype(np.float32)


def build_mlp():
    """The ticket network: 384 -> 128 -> ReLU -> Dropout(0.3) -> 6 raw logits."""
    import torch.nn as nn
    return nn.Sequential(nn.Linear(EMBED_DIM, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, len(CATEGORIES)))


# ------------------------------------------------------------------ classification
@functools.lru_cache(maxsize=None)
def _load_tfidf():
    import joblib
    return joblib.load(TFIDF_PATH)


@functools.lru_cache(maxsize=None)
def _load_mlp():
    import torch
    net = build_mlp()
    net.load_state_dict(torch.load(MLP_PATH, map_location="cpu"))
    net.eval()
    return net


def classify_ticket(text):
    """Return (category, confidence) for one ticket text using the classifier chosen in src/train_text.py."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("ticket text must be a non-empty string")
    if CHOSEN_CLASSIFIER == "mlp":
        import torch
        x = torch.from_numpy(embed_texts([light_clean(text)]))
        with torch.no_grad():
            proba = torch.softmax(_load_mlp()(x), dim=1)[0].numpy()
        classes = CATEGORIES
    else:
        pipe = _load_tfidf()
        proba = pipe.predict_proba([text])[0]
        classes = list(pipe.classes_)
    i = int(np.argmax(proba))
    return classes[i], float(proba[i])
