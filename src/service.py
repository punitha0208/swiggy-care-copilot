"""Part F: the logic behind the API endpoints (kept apart from app.py so it can be tested without a web server)."""
import threading
from collections import OrderedDict

from src import predict
from src.agent import run_agent
from src.memory import Memory
from src.text import CHOSEN_CLASSIFIER, classify_ticket, embed_texts

MODEL_VERSION = "v2"
MAX_SESSIONS = 1000
SESSIONS = OrderedDict()          # one Memory per session_id
_LOCK = threading.Lock()


def health():
    return {"status": "ok", "model_version": MODEL_VERSION, "risk_threshold": predict.RISK_THRESHOLD,
            "ticket_classifier": CHOSEN_CLASSIFIER}


def risk_response(order):
    """order: dict with the cleaned-order fields. Raises ValueError for an unknown customer_id."""
    p = predict.predict_one(order, version=MODEL_VERSION)
    return {"risk_probability": p, "risk_threshold": predict.RISK_THRESHOLD,
            "is_high_risk": bool(p >= predict.RISK_THRESHOLD), "model_version": MODEL_VERSION}


def triage_response(text):
    category, confidence = classify_ticket(text)
    return {"category": category, "confidence": confidence}


def ask_response(message, session_id):
    with _LOCK:
        mem = SESSIONS.get(session_id)
        if mem is None:
            mem = SESSIONS[session_id] = Memory()
            while len(SESSIONS) > MAX_SESSIONS:
                SESSIONS.popitem(last=False)
        r = run_agent(message, mem)
    return {"session_id": session_id, "answer": r["answer"], "tools_called": r["tools_called"], "trace": r["trace"]}


def warm_up():
    """Load models once at start-up so the first request is not slow."""
    predict.load_model(MODEL_VERSION)
    classify_ticket("warm up")
    embed_texts(["warm up"])
