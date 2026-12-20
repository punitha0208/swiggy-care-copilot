"""Part F: fill the results tables in README.md from data/processed/metrics_summary.json (written by the
training/evaluation scripts), so README numbers always equal the reports.  Run:  python -m src.build_readme"""
import json
import re

import pandas as pd

from src.mdutil import md_table


def put(text, name, content):
    pat = re.compile(rf"(<!-- {name}:START -->).*?(<!-- {name}:END -->)", re.S)
    assert pat.search(text), f"marker {name} missing in README.md"
    return pat.sub(lambda m: f"{m.group(1)}\n{content}\n{m.group(2)}", text)


def main():
    S = json.load(open("data/processed/metrics_summary.json", encoding="utf-8"))
    b, c, d = S["part_b"], S["part_c"], S["part_d"]
    rows = [
        ("B", f"Refund-risk champion: {b['champion']} (v2)", "test ROC AUC", f"{b['test_roc_auc']:.4f}"),
        ("B", "same, threshold 0.5", "precision / recall / F1", f"{b['test_precision_0.5']:.4f} / {b['test_recall_0.5']:.4f} / {b['test_f1_0.5']:.4f}"),
        ("B", f"same, RISK_THRESHOLD = {b['risk_threshold']}", "precision / recall / F1", f"{b['test_precision_at_threshold']:.4f} / {b['test_recall_at_threshold']:.4f} / {b['test_f1_at_threshold']:.4f}"),
        ("B", "same, cross-validated", "ROC AUC (5-fold, training part)", f"{b['cv_roc_auc']:.4f}"),
        ("C", "Ticket classifier 1: TF-IDF + logistic regression", "test macro-F1", f"{c['tfidf_macro_f1']:.4f}"),
        ("C", "Ticket classifier 2: MiniLM embeddings + PyTorch network", "test macro-F1", "n/a" if c.get("mlp_macro_f1") is None else f"{c['mlp_macro_f1']:.4f}"),
        ("C", "Classifier used for routing", "-", c["chosen"]),
    ]
    for m, v in d["hit"].items():
        rows.append(("D", f"Retrieval: {m}", "hit@1 / hit@3 (of 12)", f"{v['hit@1']}/12 ({100 * v['hit@1'] / 12:.1f}%) / {v['hit@3']}/12 ({100 * v['hit@3'] / 12:.1f}%)"))
    rows.append(("D", f"Hallucination check, MIN_SCORE = {d['min_score']}", "correct policy / wrongly refused / out-of-scope refused",
                 f"{d['in_scope_correct']}/12 / {d['wrongly_refused']}/12 / {d['out_of_scope_refused']}/3"))
    results = md_table(pd.DataFrame(rows, columns=["Part", "Model / method", "Metric", "Value"]), index=False)

    f = pd.DataFrame(b["fairness"]).T[["n_test", "positives", "share_predicted_risky", "recall", "precision"]]
    g = b["fairness_gaps"]
    fair = (md_table(f, index_label="city_tier", digits=4) +
            f"\n\nAbsolute gaps (Metro vs Tier-2): share flagged {g['share_predicted_risky']:.4f}, recall {g['recall']:.4f}, precision {g['precision']:.4f}. "
            f"Tier-2 has only {int(f.loc['Tier-2', 'positives'])} positive test orders, so these gaps are indicative only; "
            "the judgement on each gap and the proposed mitigation are in `docs/modelling_report.md` section 8.")
    metrics = (f"Champion (v2, {b['champion']}): test ROC AUC {b['test_roc_auc']:.4f}; at RISK_THRESHOLD {b['risk_threshold']}: "
               f"precision {b['test_precision_at_threshold']:.4f}, recall {b['test_recall_at_threshold']:.4f}, F1 {b['test_f1_at_threshold']:.4f}; "
               f"test-set cost INR {b['test_cost_inr_at_threshold']:.0f} (false positive INR 15, false negative INR 120).")
    t = open("README.md", encoding="utf-8").read()
    t = put(t, "RESULTS", results); t = put(t, "FAIRNESS", fair); t = put(t, "METRICS", metrics)
    open("README.md", "w", encoding="utf-8").write(t)
    print("README updated")


if __name__ == "__main__":
    main()
