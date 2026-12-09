"""A2: what false abstentions on real ECGs cost the headline metrics. Replaces a random k% of arm R's clean fold-9
answers with the abstention answer (no probabilities) and rescores with the patched evaluate.
Usage: python3 -I a2_overabstain_cost.py <scratch dir from a0_rows.py> <patched src>
"""
import json, random, sys
from pathlib import Path
X = Path(sys.argv[1]); sys.path.insert(0, sys.argv[2]); sys.dont_write_bytecode = True
from inek3.ecg import evaluate
from inek3.ecg.report import build_abstain_answer
evaluate.N_BOOT = 200
rows = [r for r in evaluate.read_jsonl(X / "val.jsonl") if r["variant"] == "clean"]
raw = evaluate.read_jsonl(X / "preds-R.jsonl")
for share in (0.0, 0.01, 0.02, 0.05, 0.10):
    rng = random.Random(0)
    img = [p for p in raw if p["condition"] == "image" and p["variant"] == "clean"]
    hit = set(rng.sample(range(len(img)), round(share * len(img))))
    preds = []
    for i, p in enumerate(img):
        q = dict(p)
        if i in hit:
            q["content"], q["statement_probs"] = build_abstain_answer("too_degraded"), {}
        preds.append(q)
    tmp = X / "a2.jsonl"; tmp.write_text("".join(json.dumps(p) + "\n" for p in preds))
    s = evaluate.summarize(evaluate.build_table(rows, evaluate.read_predictions(tmp), "image"))
    sens = {n: round(v["sensitivity"], 3) for n, v in s["superclass"]["per_class"].items()}
    print(f"false abstain {share:.0%}: jaccard {s['superclass']['jaccard']:.3f} supAUC {s['superclass']['macro_auroc']['estimate']:.3f} "
          f"rhyAUC {s['rhythm']['macro_auroc']['estimate']:.3f} HR MAE {s['heart_rate']['mae']:.2f} (coverage {s['heart_rate']['coverage']:.3f}) sens {sens}")
