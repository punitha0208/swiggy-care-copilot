"""Acceptance checks for Part D. Run after python -m src.eval_rag:  python -m tests.test_part_d"""
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from src.llm import MIN_SCORE, NO_ANSWER, answer, build_prompt, mock_llm
from src.rag import cosine_sim, fixed_chunks, read_policies, retrieve, section_chunks


def main():
    text = read_policies()
    sec = section_chunks(text)
    assert len(sec) == 12 and [c["id"] for c in sec] == [f"P{i:02d}" for i in range(1, 13)]
    fix = fixed_chunks(text)
    assert all(len(c["text"]) == 200 for c in fix[:-1]) and "".join(c["text"] for c in fix) == text

    rng = np.random.default_rng(0)
    for _ in range(30):
        a, b = rng.normal(size=384), rng.normal(size=384)
        assert abs(cosine_sim(a, b) - cosine_similarity(a[None], b[None])[0, 0]) < 1e-6

    hits = retrieve("How long does a UPI refund take?", k=3)
    scores = [h["score"] for h in hits]
    assert len(hits) == 3 and scores == sorted(scores, reverse=True) and hits[0]["chunk_id"] == "P02"

    p = build_prompt("q", [{"chunk_id": "P05", "text": "P05 - Failed. Reversed in 48 hours."}], [])
    for s in ("### Goal", "### Context", "### Constraint", "### Format", "### Example"):
        assert s in p
    assert "[P05]" in p and p.count("Example ") >= 2
    assert mock_llm(p) == mock_llm(p) and mock_llm(p).endswith("[P05]")

    for q in ["What is the capital of Australia?", "Recommend a good laptop under 60000 rupees",
              "How do I invest in mutual funds?"]:
        assert answer(q) == NO_ANSWER == "No policy found for this question.", q
    assert answer("Can I pay by cash for a 3000 rupee order?").endswith("[P06]")
    report = open("docs/rag_report.md", encoding="utf-8").read()
    assert f"MIN_SCORE = {MIN_SCORE}" in report
    print("Part D checks passed")


if __name__ == "__main__":
    main()
