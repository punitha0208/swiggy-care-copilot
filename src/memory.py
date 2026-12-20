"""Part E: conversation memory = buffer + key facts + vector memory, with a context-window guard."""
import re

from src.rag import cosine_sim
from src.text import embed_texts

MAX_CONTEXT_TOKENS = 150   # tokens are approximated as whitespace-separated words

_NAME = re.compile(r"(?:\b[Ii] am|\b[Ii]'m|\b[Mm]y name is)\s+([A-Z][a-z]+)")
_CITY = re.compile(r"\bfrom\s+([A-Z][a-z]+(?:\s[A-Z][a-z]+)?)")
_ORDER = re.compile(r"\bORD\d{6}\b", re.I)


def count_tokens(text):
    return len(str(text).split())


def extract_facts(text):
    """Key facts stated in one message: name ('I am X' / 'My name is X'), city ('from X'), last order ID."""
    facts = {}
    m = _NAME.search(text)
    if m:
        facts["name"] = m.group(1)
    m = _CITY.search(text)
    if m:
        facts["city"] = m.group(1)
    ids = _ORDER.findall(text)
    if ids:
        facts["last_order_id"] = ids[-1].upper()
    return facts


class Memory:
    """One Memory per conversation session."""

    def __init__(self, embedder=None):
        self.buffer = []          # every turn: {'role': 'user'|'AI', 'text': ...}
        self.facts = {}           # name, city, last_order_id
        self.vectors = []         # {'turn', 'text', 'vector'} for every user turn
        self.turn = 0             # number of user turns so far
        self._embed = embedder or embed_texts

    # ---------------------------------------------------------- key facts
    def update_facts(self, text):
        self.facts.update(extract_facts(text))

    def get_fact(self, key, default=None):
        return self.facts.get(key, default)

    # ------------------------------------------------------------- buffer
    def add_turn(self, role, text):
        """Append a turn to the buffer. A user turn also updates key facts and is embedded into vector memory."""
        self.buffer.append({"role": role, "text": text})
        if role == "user":
            self.turn += 1
            self.update_facts(text)
            self.vectors.append({"turn": self.turn, "text": text, "vector": self._embed([text])[0]})

    def history_for_prompt(self):
        """Most recent turns whose total approximated tokens fit in MAX_CONTEXT_TOKENS.
        Older turns drop out of this view only; they stay in the vector memory and key facts."""
        view, total = [], 0
        for t in reversed(self.buffer):
            n = count_tokens(t["text"])
            if total + n > MAX_CONTEXT_TOKENS:
                break
            view.append(t); total += n
        return list(reversed(view))

    def buffer_tokens(self):
        return sum(count_tokens(t["text"]) for t in self.history_for_prompt())

    def dropped_older_turns(self):
        return len(self.history_for_prompt()) < len(self.buffer)

    # ------------------------------------------------------------- vector
    def recall(self, query, k=2):
        """The k most similar past USER turns by cosine similarity: [{'turn', 'text', 'score'}]."""
        if not self.vectors:
            return []
        q = self._embed([query])[0]
        scored = [{"turn": v["turn"], "text": v["text"], "score": cosine_sim(q, v["vector"])} for v in self.vectors]
        return sorted(scored, key=lambda r: -r["score"])[:k]
