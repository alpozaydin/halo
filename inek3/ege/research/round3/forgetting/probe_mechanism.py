"""Mechanism checks on the round-3 probe rows (default leg, 20 items x 3 seeds, base vs LoRA).
1. MCQ audit: every MMLU / MMLU-Pro row whose final 'Answer:' line names more than one letter (multi-label bleed).
2. Math: LoRA score split by whether the content shows working (>40 chars) or is a bare \\boxed{N}.
3. Difficulty: LoRA item accuracy vs the base model's reasoning length on the same item (a no-CoT model fails
   the items base had to think longest about; random weight damage would not track difficulty).
4. BFCL: what LoRA wrote instead of the call.
Usage: python3 probe_mechanism.py ROOT/inek3/ege/research/round3/data/geneval-probe"""
import json, re, sys, statistics as st
from collections import defaultdict
from pathlib import Path
root = Path(sys.argv[1])
def load(arm, b): return [json.loads(l) for l in open(root / arm / f"{b}.jsonl")]
ANS = re.compile(r"(?:\*\*)?(?:final\s+answer|answer)(?:\*\*)?\s*[:：]\s*(.+)", re.I)
print("== 1. MCQ multi-letter audit ==")
for b in ["mmlu", "mmlu_pro"]:
    for arm in ["base_default", "lora_default"]:
        rows = load(arm, b); multi = []
        for r in rows:
            lines = ANS.findall(r["content"] or "")
            if any(len(re.findall(r"\b[A-J]\b", l.split("\n")[0])) > 1 for l in lines):
                multi.append((r["id"], r["seed"], r["score"], (r["content"] or "")[:80].replace("\n", " | ")))
        print(f"{b:8s} {arm:13s} rows={len(rows)} multi-letter rows={len(multi)} scored-1 among them={sum(m[2] for m in multi):.0f}")
        for m in multi: print("    ", m)
print("\n== 2. Math: LoRA score by working shown ==")
for b in ["gsm8k", "math500"]:
    rows = load("lora_default", b)
    bare = [r for r in rows if len((r["content"] or "").strip()) <= 40]
    work = [r for r in rows if len((r["content"] or "").strip()) > 40]
    f = lambda xs: (len(xs), round(sum(r["score"] for r in xs) / len(xs), 3) if xs else None)
    print(f"{b:8s} bare (n, acc)={f(bare)}  with working (n, acc)={f(work)}")
print("\n== 3. LoRA accuracy vs base reasoning length on the same item ==")
for b in ["gsm8k", "math500", "mmlu", "mmlu_pro", "ifeval"]:
    base = load("base_default", b); lora = load("lora_default", b)
    blen = defaultdict(list); lsc = defaultdict(list); bsc = defaultdict(list)
    for r in base: blen[r["id"]].append(r["completion_tokens"]); bsc[r["id"]].append(r["score"])
    for r in lora: lsc[r["id"]].append(r["score"])
    items = sorted(blen, key=lambda i: st.median(blen[i]))
    half = len(items) // 2
    easy, hard = items[:half], items[half:]
    acc = lambda its, d: round(sum(sum(d[i]) for i in its) / sum(len(d[i]) for i in its), 3)
    print(f"{b:8s} items={len(items)} base-easy half (median base tokens <= {st.median(blen[easy[-1]]):.0f}): LoRA {acc(easy, lsc)} base {acc(easy, bsc)} | base-hard half: LoRA {acc(hard, lsc)} base {acc(hard, bsc)}")
print("\n== 4. BFCL LoRA rows ==")
rows = load("lora_default", "bfcl")
cats = defaultdict(int)
for r in rows: cats[r["id"].rsplit("_", 1)[0]] += 1
print("categories:", dict(cats), "| tool calls:", sum(r["n_tool_calls"] for r in rows), "| empty content:", sum(1 for r in rows if not r["content"]))
for r in rows[:6]: print("   ", r["id"], repr((r["content"] or "")[:110]))

print("\n== 5. Within-item contrast (removes item difficulty): items whose LoRA seeds include both a bare and a worked answer ==")
for b in ["gsm8k", "math500"]:
    by = defaultdict(list)
    for r in load("lora_default", b): by[r["id"]].append(r)
    mixed = {i: rs for i, rs in by.items() if any(len((r["content"] or "").strip()) <= 40 for r in rs) and any(len((r["content"] or "").strip()) > 40 for r in rs)}
    bare = [r["score"] for rs in mixed.values() for r in rs if len((r["content"] or "").strip()) <= 40]
    work = [r["score"] for rs in mixed.values() for r in rs if len((r["content"] or "").strip()) > 40]
    print(f"{b:8s} mixed items={len(mixed)} bare rows={len(bare)} acc={sum(bare)/max(1,len(bare)):.3f} | worked rows={len(work)} acc={sum(work)/max(1,len(work)):.3f}")
    for i, rs in mixed.items():
        print("    ", i, [(int(r["score"]), "work" if len((r["content"] or "").strip()) > 40 else "bare") for r in sorted(rs, key=lambda r: r["seed"])])

print("\n== 6. Revised split (review 14 S1): 'worked' = the answer writes an equation ('=') AND is longer than 40 chars; else bare/sentence ==")
print("   (a short '\\boxed{x=3}' is not working; checked by hand against every row over 40 chars)")
print("   (the len>40 rule above counts bare matrix answers, math500 precalculus/881 x3, and one-sentence answers as worked)")
def worked(r): c = (r["content"] or "").strip(); return "=" in c and len(c) > 40
for b in ["gsm8k", "math500"]:
    rows = load("lora_default", b)
    w = [r for r in rows if worked(r)]; n = [r for r in rows if not worked(r)]
    s = lambda xs: f"{sum(int(r['score']) for r in xs)}/{len(xs)}"
    by = defaultdict(list)
    for r in rows: by[r["id"]].append(r)
    mixed = {i: rs for i, rs in by.items() if any(worked(r) for r in rs) and any(not worked(r) for r in rs)}
    pw = [r for rs in mixed.values() for r in rs if worked(r)]; pn = [r for rs in mixed.values() for r in rs if not worked(r)]
    print(f"{b:8s} whole set: worked {s(w)}  not worked {s(n)} | paired ({len(mixed)} items): worked {s(pw)}  not worked {s(pn)}")
    for r in w: print("     worked:", r["id"], r["seed"], int(r["score"]))
