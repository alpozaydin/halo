"""Per-benchmark statistics of the round-3 general-ability probe rows (base vs LoRA, default leg).
Usage: python3 probe_stats.py ROOT/inek3/ege/research/round3/data/geneval-probe"""
import json, sys, statistics as st
from pathlib import Path
root = Path(sys.argv[1])
benches = ["gsm8k", "math500", "mmlu", "mmlu_pro", "ifeval", "bfcl"]
def load(arm, b):
    return [json.loads(l) for l in open(root / arm / f"{b}.jsonl")]
for b in benches:
    for arm in ["base_default", "lora_default"]:
        rows = load(arm, b)
        n = len(rows)
        sc = sum(r["score"] for r in rows) / n
        ct = [r["completion_tokens"] for r in rows]
        reason = sum(1 for r in rows if r["reasoning_chars"] > 0)
        cc = [r["content_chars"] for r in rows]
        tc = sum(r["n_tool_calls"] for r in rows)
        pt = st.median(r["prompt_tokens"] for r in rows)
        fr = {}
        for r in rows: fr[r["finish_reason"]] = fr.get(r["finish_reason"], 0) + 1
        print(f"{b:9s} {arm:13s} n={n:2d} score={sc:.3f} reason_rows={reason:2d} med_ct={st.median(ct):7.0f} max_ct={max(ct):6d} med_content_chars={st.median(cc):6.0f} tool_calls={tc:2d} med_prompt_tok={pt} finish={fr}")
    # same-id prompt tokens
    bp = {(r["id"], r["seed"]): r for r in load("base_default", b)}
    lp = {(r["id"], r["seed"]): r for r in load("lora_default", b)}
    common = set(bp) & set(lp)
    diff = [lp[k]["prompt_tokens"] - bp[k]["prompt_tokens"] for k in common]
    ids_b = sorted({k[0] for k in bp}); ids_l = sorted({k[0] for k in lp})
    print(f"   same (id,seed) pairs={len(common)} prompt_tok diff lora-base: set={sorted(set(diff))}; same item ids: {ids_b == ids_l}")
