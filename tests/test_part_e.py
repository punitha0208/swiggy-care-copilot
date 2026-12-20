"""Acceptance checks for Part E. Run after Parts A-D:  python -m tests.test_part_e"""
from src.agent import run_agent
from src.memory import MAX_CONTEXT_TOKENS, Memory
from src.tools import check_delay_compensation, get_order_details, predict_refund_risk, search_policy


def main():
    for f in (get_order_details, check_delay_compensation, predict_refund_risk, search_policy):
        assert f.__doc__
    assert "error" in get_order_details("ORD00026") and "error" in get_order_details("ORD999999")
    for oid, d, a in [("ORD000266", 104, 100), ("ORD000047", 58, 50), ("ORD000009", 30, 50), ("ORD000001", 29, 0), ("ORD000002", 8, 0)]:
        c = check_delay_compensation(oid)
        assert (c["delay_min"], c["compensation_inr"], c["policy_id"]) == (d, a, "P01"), (oid, c)

    r = run_agent("Where is ORD00026?", Memory()); assert r["tools_called"] == []
    r = run_agent("   ", Memory()); assert r["tools_called"] == []
    r = run_agent("ORD999999 never reached me", Memory()); assert r["tools_called"] == ["get_order_details"]
    r = run_agent("How long does a card refund take?", Memory()); assert r["answer"].endswith("[P02]")
    for t in r["trace"]:
        assert {"thought", "action", "action_input", "observation"} <= set(t)

    m = Memory()
    out = [run_agent(x, m) for x in ["Hi, I am Aarav from Pune.", "My order ORD000266 was very late.", "Will I get any compensation for it?"]]
    assert "104" in out[2]["answer"] and "INR 100" in out[2]["answer"]
    assert m.get_fact("name") == "Aarav" and m.get_fact("city") == "Pune" and m.get_fact("nothing", "x") == "x"
    assert all(o["buffer_tokens"] <= MAX_CONTEXT_TOKENS for o in out)
    report = open("docs/agent_report.md", encoding="utf-8").read()
    assert "FAIL" not in report, "see docs/agent_report.md: a transcript or scenario check failed"
    print("Part E checks passed")
if __name__ == "__main__":
    main()
 