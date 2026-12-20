"""Part E: the care agent. Four stages: Perceive -> Reason -> Act -> Observe, one pass per message.
Rule table (also documented in docs/agent_report.md) is in RULE_TABLE below."""
import re

from src import llm, tools
from src.memory import Memory, extract_facts
from src.text import classify_ticket

TOOL_NAMES = {"get_order_details", "check_delay_compensation", "predict_refund_risk", "search_policy"}

RULE_TABLE = [
    ("R1", "message is empty or whitespace only", "no tool; polite refusal"),
    ("R2", "message contains an order-like ID that is not ORD + exactly six digits (e.g. ORD00026)", "no tool; polite refusal"),
    ("R3", "message contains a well-formed order ID", "get_order_details first, exactly once"),
    ("R4", "R3 and get_order_details returns the not-found error", "no other tool; polite refusal"),
    ("R5", "R3 and the order exists (any ticket class)", "check_delay_compensation, then predict_refund_risk"),
    ("R6", "R5 and the message also asks about policy (policy / timeline / how long / how many days / rules)", "also search_policy"),
    ("R7", "no order ID in the message, message only introduces the customer (name / city)", "no tool; greeting from key facts [MEMORY]"),
    ("R8", "no order ID, asks for a remembered fact (my name / which order)", "no tool; answer from key facts [MEMORY]"),
    ("R9", "no order ID, asks what was said before (what did I ask / I said / earlier, asked as a question)", "no tool; answer from vector-memory recall [MEMORY]"),
    ("R10", "no order ID, a remembered order ID exists and the message concerns lateness or compensation (class late_delivery or a late/delay/compensation/wait keyword)", "get_order_details, check_delay_compensation, predict_refund_risk on the remembered ID"),
    ("R11", "none of the above", "search_policy (top-3 chunks; refuse if top-1 score is below MIN_SCORE)"),
]

_ORDER_LIKE = re.compile(r"\bORD(?=\w*\d)\w*", re.I)
_LATE_WORDS = re.compile(r"\b(late|later|delay|delayed|compensation|compensate|wait|waiting|waited|credit)\b", re.I)
_POLICY_CUES = re.compile(r"\b(policy|policies|timeline|how long|how many days|rules?)\b", re.I)
_MEMORY_FACT = re.compile(r"\b(my name|which order|remind me|what is my name|what'?s my name)\b", re.I)
_MEMORY_RECALL = re.compile(r"\b(what did i|did i (?:ask|say|mention)|i asked|i said|i mentioned)\b|\bearlier\b(?=.*\?)", re.I)
_INTRO_STRIP = [re.compile(p, re.I) for p in (r"\b(hi|hello|hey|good (?:morning|afternoon|evening))\b",
                r"\b(?:i am|i'm|my name is)\s+\w+", r"\bfrom\s+\w+(?:\s\w+)?", r"[^\w\s]")]
_RECALL_TRIGGERS = re.compile(r"\b(what did i (?:ask|say|mention)|did i (?:ask|say|mention)|earlier|previously|i asked|i said|i mentioned)\b", re.I)


def _entry(thought, action, action_input, observation):
    return {"thought": thought, "action": action, "action_input": action_input, "observation": observation}


def _is_intro_only(msg):
    rest = msg
    for p in _INTRO_STRIP:
        rest = p.sub(" ", rest)
    return bool(extract_facts(msg)) and not rest.split()


def _call(trace, thought, name, arg):
    result = getattr(tools, name)(arg)
    trace.append(_entry(thought, name, arg, result))
    return result


def _order_text(oid, comp, risk, o):
    delay, amount = comp["delay_min"], comp["compensation_inr"]
    if delay > 0:
        s = (f"Order {oid} was promised in {o['promised_eta_min']} minutes and delivered in {o['actual_delivery_min']} minutes, "
             f"a delay of {delay} minutes. ")
    else:
        s = f"Order {oid} was delivered within the promised {o['promised_eta_min']} minutes. "
    if amount:
        s += f"Under policy P01 the late-delivery compensation is INR {amount}."
    else:
        s += "Under policy P01 no compensation applies because the delay is under 30 minutes."
    if risk.get("is_high_risk"):
        s += (f" This order is flagged as high refund risk (probability {risk['risk_probability']:.2f}), "
              "so a care executive will review it before any automatic rejection.")
    return s


def run_agent(message, session=None):
    """Handle one customer message. `session` is a Memory (a new one is made if None).
    Returns {'answer', 'trace', 'tools_called', 'perceived', 'memory_used', 'recalled', 'buffer_tokens',
    'dropped_older_turns'}; every trace entry has thought, action, action_input and observation."""
    mem = session if session is not None else Memory()
    trace, memory_used, recalled_main = [], [], None
    msg = message if isinstance(message, str) else ""

    # ------------------------------------------------------------ Perceive
    candidates = _ORDER_LIKE.findall(msg)
    valid = [c.upper() for c in candidates if re.fullmatch(r"ORD\d{6}", c.upper())]
    malformed = [c for c in candidates if not re.fullmatch(r"ORD\d{6}", c.upper())]
    category, confidence = (classify_ticket(msg) if msg.strip() else (None, 0.0))
    perceived = {"text": msg, "order_id": valid[0] if valid else None, "malformed_ids": malformed,
                 "category": category, "confidence": confidence}
    history = mem.history_for_prompt()                      # buffer view for this turn's prompt
    view_tokens, dropped = mem.buffer_tokens(), mem.dropped_older_turns()
    recalled = mem.recall(msg, k=2) if msg.strip() else []   # recalled turns also go into the prompt

    def finish(answer):
        mem.add_turn("user", msg)
        mem.add_turn("AI", answer)
        return {"answer": answer, "trace": trace, "tools_called": [t["action"] for t in trace if t["action"] in TOOL_NAMES],
                "perceived": perceived, "memory_used": memory_used, "recalled_in_prompt": recalled, "recalled_answer": recalled_main or [],
                "buffer_tokens": view_tokens, "dropped_older_turns": dropped}

    # -------------------------------------------------------------- Reason
    if not msg.strip():
        trace.append(_entry("R1: the message is empty, so there is nothing to act on.", "refuse", {"reason": "empty message"}, "no tool called"))
        return finish("Sorry, I did not receive a message. Please tell me what you need help with, for example an order ID and what went wrong.")
    if malformed:
        trace.append(_entry(f"R2: {malformed[0]!r} is not a valid order ID (ORD followed by exactly six digits), so I will not look anything up.",
                            "refuse", {"reason": "malformed order ID", "value": malformed[0]}, "no tool called"))
        return finish(f"Sorry, {malformed[0]} does not look like a valid order ID. Order IDs are ORD followed by exactly six digits, "
                      "for example ORD000266. Could you check it and send it again?")

    oid = perceived["order_id"]
    remembered = mem.get_fact("last_order_id")
    first_chunk, details = None, None
    if oid:                                                           # R3
        d = details = _call(trace, f"R3: the message has the well-formed order ID {oid}; look the order up first.", "get_order_details", oid)
        if "error" in d:                                              # R4
            trace.append(_entry("R4: the order was not found, so no other tool is useful.", "refuse", {"reason": "order not found", "order_id": oid}, "no further tool called"))
            return finish(f"Sorry, I could not find order {oid}. Please check the order ID and try again.")
    elif _is_intro_only(msg):                                         # R7
        # facts of this message are stored only when the turn is added, so read them from the text as well
        tmp = Memory(embedder=lambda x: [[0.0]] * len(x)); tmp.update_facts(msg)
        name, city = tmp.get_fact("name", mem.get_fact("name")), tmp.get_fact("city", mem.get_fact("city"))
        who = " ".join(x for x in [name, f"from {city}" if city else None] if x)
        trace.append(_entry("R7: the customer only introduced themselves; greet them using the key facts.", "memory_lookup", {"facts": ["name", "city"]}, {"name": name, "city": city}))
        memory_used.append("key_facts")
        first_chunk = {"source": "MEMORY", "text": f"Hello {who}, thanks for reaching out. How can I help you today?" if who else "Hello, thanks for reaching out. How can I help you today?"}
    elif _MEMORY_FACT.search(msg):                                    # R8
        parts = []
        parts.append(f"You complained about order {remembered}." if remembered else "I do not have an order ID from you yet.")
        parts.append(f"Your name is {mem.get_fact('name')}." if mem.get_fact("name") else "I do not have your name yet.")
        obs = {"last_order_id": remembered, "name": mem.get_fact("name")}
        trace.append(_entry("R8: the customer asks for facts they gave earlier; answer from the key facts.", "memory_lookup", {"facts": ["last_order_id", "name"]}, obs))
        memory_used.append("key_facts")
        first_chunk = {"source": "MEMORY", "text": " ".join(parts)}
    elif _MEMORY_RECALL.search(msg):                                  # R9
        topic = _RECALL_TRIGGERS.sub(" ", msg).strip(" ?.!") or msg
        rec = mem.recall(topic, k=2)
        trace.append(_entry("R9: the customer asks what they said earlier; search the vector memory of past turns.", "memory_lookup", {"recall_query": topic, "k": 2}, rec))
        memory_used.append("vector_memory")
        if rec:
            recalled_main = rec
            first_chunk = {"source": "MEMORY", "text": f"Earlier, in turn {rec[0]['turn']}, you asked: \"{rec[0]['text']}\" (similarity {rec[0]['score']:.2f})."}
        else:
            first_chunk = {"source": "MEMORY", "text": "I do not have any earlier question from you to recall."}
    elif remembered and (category == "late_delivery" or _LATE_WORDS.search(msg)):   # R10
        oid = remembered
        memory_used.append("key_facts")
        d = details = _call(trace, f"R10: no order ID in the message, but {oid} is remembered and the message is about lateness or compensation.", "get_order_details", oid)
        if "error" in d:
            trace.append(_entry("R4: the remembered order was not found.", "refuse", {"reason": "order not found", "order_id": oid}, "no further tool called"))
            return finish(f"Sorry, I could not find order {oid}. Please check the order ID and try again.")

    policy_hits, policy_only = None, False
    if first_chunk is None and oid:                                   # R5 / R10 continue
        comp = _call(trace, "R5: apply the P01 late-delivery rule to this order.", "check_delay_compensation", oid)
        risk = _call(trace, "R5: check whether the order is at high refund risk.", "predict_refund_risk", oid)
        first_chunk = {"source": comp["policy_id"], "text": _order_text(oid, comp, risk, details)}
        if _POLICY_CUES.search(msg):                                  # R6
            res = _call(trace, "R6: the message also asks about policy; retrieve the relevant policy text.", "search_policy", msg)
            policy_hits = res["results"]
    elif first_chunk is None:                                         # R11
        res = _call(trace, "R11: no order or memory path applies; answer from the policy handbook.", "search_policy", msg)
        policy_hits, policy_only = res["results"], True
        first_chunk = {"source": policy_hits[0]["chunk_id"], "text": policy_hits[0]["text"]}

    # ------------------------------------------------------------- Observe
    chunks = [first_chunk]
    if policy_hits:
        chunks += [{"source": h["chunk_id"], "text": h["text"]} for h in (policy_hits[1:] if policy_only else policy_hits)]
    facts = ", ".join(f"{k}: {v}" for k, v in mem.facts.items())
    if facts:
        chunks.append({"source": "MEMORY", "text": f"Key facts: {facts}"})
    for r in recalled:
        chunks.append({"source": "MEMORY", "text": f"Recalled turn {r['turn']} (similarity {r['score']:.2f}): {r['text']}"})
    sufficient = policy_hits[0]["score"] >= llm.MIN_SCORE if policy_only else True
    prompt = llm.build_prompt(msg, chunks, history, sufficient=sufficient)
    answer = llm.mock_llm(prompt)
    trace.append(_entry("Combine the tool results and memory into the prompt and let the mock LLM write the answer.", "respond",
                        {"context_sources": [c["source"] for c in chunks], "buffer_tokens": view_tokens}, answer))
    return finish(answer)
