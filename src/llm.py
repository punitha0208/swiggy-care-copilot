"""Part D: prompt builder, deterministic mock LLM and the grounded answer() function.
No network service is ever called."""
import re

from src.rag import retrieve

MIN_SCORE = 0.29  # placeholder until python -m src.eval_rag sets it from the evidence in docs/rag_report.md
NO_ANSWER = "No policy found for this question."
MAX_WORDS = 80

GOAL = ("You are a Swiggy care assistant. Answer the customer's question using only the context below, "
        "so every statement can be traced back to a policy or to remembered facts.")
CONSTRAINT = ("- Answer only from the Context; do not use outside knowledge.\n"
              "- Cite the source tag (for example [P05]) at the end of the answer.\n"
              "- If the Context does not contain the answer, say so plainly: reply exactly "
              f"\"{NO_ANSWER}\"\n"
              f"- Keep the answer under {MAX_WORDS} words.")
FORMAT = ("Plain text, one short paragraph, no lists. The last characters of the answer are the source tag in "
          "square brackets, for example: ... within 48 hours. [P05]")
EXAMPLE = (
    "Example 1 (answer with citation)\n"
    "Context: [P06] P06 - Cash on Delivery Rules. Cash on Delivery is available only for orders up to 2000 INR. "
    "Orders above 2000 INR must be paid online.\n"
    "Question: Can I pay cash for a 2500 rupee order?\n"
    "Answer: Cash on Delivery is available only for orders up to 2000 INR, so a 2500 INR order must be paid online. [P06]\n\n"
    "Example 2 (refusal: no policy applies)\n"
    "Context: [P06] P06 - Cash on Delivery Rules. Cash on Delivery is available only for orders up to 2000 INR.\n"
    "CONTEXT STATUS: INSUFFICIENT\n"
    "Question: What is the capital of Australia?\n"
    f"Answer: {NO_ANSWER}")


def _norm(text):
    return " ".join(str(text).split())


def build_prompt(query, chunks, history=None, sufficient=True):
    """One prompt string with the sections Goal, Context, Constraint, Format and Example.
    chunks: list of dicts with 'text' and a source tag in 'source' (or 'chunk_id'), e.g. P05 or MEMORY.
    history: list of {'role','text'} dicts (or strings) shown under the question."""
    hist = ""
    if history:
        lines = [f"{h['role']}: {_norm(h['text'])}" if isinstance(h, dict) else _norm(h) for h in history]
        hist = "\nConversation so far:\n" + "\n".join(lines)
    ctx = [f"[{c.get('source') or c.get('chunk_id')}] {_norm(c['text'])}" for c in chunks]
    status = "SUFFICIENT" if sufficient and chunks else "INSUFFICIENT"
    return ("### Goal\n" + GOAL + f"\nCustomer question: {_norm(query)}{hist}\n\n"
            "### Context\n" + "\n".join(ctx) + f"\nCONTEXT STATUS: {status}\n\n"
            "### Constraint\n" + CONSTRAINT + "\n\n### Format\n" + FORMAT + "\n\n### Example\n" + EXAMPLE + "\n")


def system_prompt_text():
    """The static part of the prompt (everything except the question, context and history)."""
    return ("# System prompt (static part)\n\n### Goal\n" + GOAL + "\n\n### Context\n"
            "(filled at run time: retrieved policy chunks, tool results and remembered facts, each prefixed with "
            "its source tag such as [P05] or [MEMORY], followed by a CONTEXT STATUS line)\n\n"
            "### Constraint\n" + CONSTRAINT + "\n\n### Format\n" + FORMAT + "\n\n### Example\n" + EXAMPLE + "\n")


def _context_section(prompt):
    m = re.search(r"### Context\n(.*?)\n### Constraint", prompt, re.S)
    return m.group(1) if m else ""


def mock_llm(prompt):
    """Deterministic stand-in for an LLM: parses only the Context section of the prompt and answers from the
    FIRST context chunk, ending with that chunk's source tag. Returns NO_ANSWER when the context is insufficient."""
    ctx = _context_section(prompt)
    if "CONTEXT STATUS: INSUFFICIENT" in ctx:
        return NO_ANSWER
    first = next((re.match(r"\[([^\]]+)\]\s*(.*)", ln) for ln in ctx.splitlines() if re.match(r"\[[^\]]+\]", ln)), None)
    if first is None:
        return NO_ANSWER
    tag, text = first.group(1), first.group(2)
    text = re.sub(r"^P\d{2} - .*?\.\s+", "", text)           # drop the policy title
    words, out = 0, []
    for s in re.split(r"(?<=[.!?])\s+", text):
        n = len(s.split())
        if out and words + n > MAX_WORDS - 15:
            break
        out.append(s); words += n
    return f"{' '.join(out)} [{tag}]"


def answer(query, k=3):
    """Retrieve the top chunks, check the top-1 cosine score against MIN_SCORE, build the prompt, call mock_llm."""
    hits = retrieve(query, k=k)
    sufficient = hits[0]["score"] >= MIN_SCORE
    return mock_llm(build_prompt(query, hits, history=None, sufficient=sufficient))
