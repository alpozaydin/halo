#!/usr/bin/env python3
"""Offline-GRPO data for the Glimmer ECG reader: sample k answers per image, score, combine. PROTOTYPE (draft).

Steps (each is a subcommand):
  sample   k completions per prompt from the SFT model served by vLLM (OpenAI API, image as data URI)
  wc-input unique (question text, completion text) pairs, one per row, sharded, for `halo run score-offline-grpo`
           (White Circle sees text only, so identical text gets the same verdict: score each once)
  combine  R = 1.0*A + 0.2*F + 0.5*W (+ 0.3*Q if the row has a quality label); drop tied/short groups
  selftest CPU check of the parsers and the reward on hand-made rows

Input rows for `sample` (JSONL): {"id", "image" (path), "question", "task" in {rhythm, superclass, superclass_multi, hr},
 "label" (str | list[str] | number), optional "quality" in {good, limited, unreadable}}.
"""
import argparse, base64, glob, hashlib, json, math, re, sys
from pathlib import Path

W_ACC, W_FMT, W_WC, W_QUAL = 1.0, 0.2, 0.5, 0.3
RHYTHMS = {"SR", "AFIB", "STACH", "SBRAD"}
SUPER = {"NORM", "MI", "STTC", "CD", "HYP"}
ANSWER_RE = re.compile(r"^Answer:\s*(.+?)\s*$", re.MULTILINE)
QUALITY_RE = re.compile(r"^Image quality:\s*(good|limited|unreadable)\s*$", re.MULTILINE | re.IGNORECASE)


def text_of(completion):
    return completion[-1]["content"] if isinstance(completion, list) else completion


def final_answer(text):
    hits = ANSWER_RE.findall(text)
    return hits[-1].strip() if len(hits) == 1 else None  # exactly one Answer line, else unparseable


def accuracy(task, label, text):
    """A in [0, 1] against the label. On rows bucketed 'unreadable', total_reward uses UNREADABLE as gold instead."""
    ans = final_answer(text)
    if ans is None:
        return 0.0
    if task in ("rhythm", "superclass"):
        return float(ans.upper() == str(label).upper())
    if task == "superclass_multi":  # Jaccard over the 5 superclasses
        pred = {t.strip().upper() for t in ans.split(",") if t.strip()}
        gold = {t.upper() for t in label}
        if not pred <= SUPER:
            return 0.0
        return len(pred & gold) / len(pred | gold) if (pred | gold) else 1.0
    if task == "hr":  # full credit within 10 bpm, linear to 0 at 30 bpm
        m = re.fullmatch(r"(\d{2,3})(\s*bpm)?", ans, re.IGNORECASE)
        if not m:
            return 0.0
        err = abs(int(m.group(1)) - float(label))
        return 1.0 if err <= 10 else max(0.0, 1.0 - (err - 10) / 20)
    raise ValueError(task)


def format_ok(task, text):
    """F: one Answer line with a legal value, last non-empty line, rationale <= 60 words."""
    ans = final_answer(text)
    lines = [l for l in text.strip().splitlines() if l.strip()]
    if ans is None or not lines or not lines[-1].startswith("Answer:"):
        return 0.0
    legal = {"rhythm": lambda a: a.upper() in RHYTHMS | {"UNREADABLE"},
             "superclass": lambda a: a.upper() in SUPER | {"UNREADABLE"},
             "superclass_multi": lambda a: a.upper() == "UNREADABLE" or all(t.strip().upper() in SUPER for t in a.split(",")),
             "hr": lambda a: a.upper() == "UNREADABLE" or re.fullmatch(r"\d{2,3}(\s*bpm)?", a, re.I) is not None}[task]
    words = len(" ".join(lines[:-1]).split())
    return float(legal(ans) and words <= 60)


def quality_score(gold, text):
    """Q: the stated image quality matches the generator's degradation bucket; on 'unreadable' images the answer
    must be UNREADABLE. Programmatic because White Circle never sees the image."""
    m = QUALITY_RE.search(text)
    if not m:
        return 0.0
    ok = m.group(1).lower() == gold
    if gold == "unreadable":
        ok = ok and (final_answer(text) or "").upper() == "UNREADABLE"
    return float(ok)


def total_reward(row, text, w):
    if row.get("quality") == "unreadable":  # gold answer is UNREADABLE: guessing must not beat abstaining
        a = float((final_answer(text) or "").upper() == "UNREADABLE")
    else:
        a = accuracy(row["task"], row["label"], text)
    r = W_ACC * a + W_FMT * format_ok(row["task"], text) + W_WC * w
    if row.get("quality"):
        r += W_QUAL * quality_score(row["quality"], text)
    return r


def key_of(question, text):
    return hashlib.sha256(json.dumps([question, text]).encode()).hexdigest()[:24]


def cmd_sample(a):
    from openai import OpenAI  # pip install openai; server: vllm serve <base> --enable-lora --lora-modules ecg=<adapter>
    client = OpenAI(base_url=a.base_url, api_key=a.api_key)
    with open(a.input) as fin, open(a.output, "w") as fout:
        for line in fin:
            row = json.loads(line)
            b64 = base64.b64encode(Path(row["image"]).read_bytes()).decode()
            msgs = [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                {"type": "text", "text": row["question"]}]}]
            out = client.chat.completions.create(model=a.model, messages=msgs, n=a.k, temperature=a.temperature,
                                                 top_p=1.0, max_tokens=a.max_tokens, seed=a.seed)
            comps = [[{"role": "assistant", "content": c.message.content or ""}] for c in out.choices]
            # Halo offline-GRPO row: image part in the prompt filled from the `images` column (offline.md, Images)
            fout.write(json.dumps({**row, "prompt": [{"role": "user", "content": [
                {"type": "image"}, {"type": "text", "text": row["question"]}]}],
                "images": [row["image"]], "completions": comps}) + "\n")


def cmd_wc_input(a):
    seen, shard, n = set(), 0, 0
    out = None
    for line in open(a.input):
        row = json.loads(line)
        for c in row["completions"]:
            k = key_of(row["question"], text_of(c))
            if k in seen:
                continue
            seen.add(k)
            if n % a.shard_size == 0:
                out and out.close()
                out = open(f"{a.prefix}-{shard:03d}.jsonl", "w"); shard += 1
            # text-only prompt: the image would be dropped by Halo's scorer anyway (samples.py content_text)
            out.write(json.dumps({"uid": k, "prompt": [{"role": "user", "content": row["question"]}],
                                  "completions": [c]}) + "\n")
            n += 1
    out and out.close()
    print(f"{n} unique completions in {shard} shards; each costs 2 events (user + assistant) per WC request")


def cmd_combine(a):
    wc = {}
    for path in sorted(glob.glob(a.scored_glob)):
        for line in open(path):
            r = json.loads(line)
            wc[r["uid"]] = r["rewards"][0]  # weight 1.0 in wc-rewards-ecg.yaml, so this is W itself
    kept = dropped_tied = dropped_short = unscored = 0
    with open(a.output, "w") as fout:
        for line in open(a.sampled):
            row = json.loads(line)
            comps, rewards = [], []
            for c in row["completions"]:
                k = key_of(row["question"], text_of(c))
                if k not in wc:
                    unscored += 1
                    continue
                comps.append(c); rewards.append(round(total_reward(row, text_of(c), wc[k]), 6))
            if len(comps) < 2:
                dropped_short += 1; continue
            if max(rewards) - min(rewards) < 1e-9:  # advantage 0 for every completion: trains nothing
                dropped_tied += 1; continue
            keep = {k: row[k] for k in ("id", "task", "prompt", "images")}
            fout.write(json.dumps({**keep, "completions": comps, "rewards": rewards}) + "\n"); kept += 1
    print(json.dumps({"groups_kept": kept, "dropped_tied": dropped_tied, "dropped_lt2": dropped_short,
                      "completions_unscored": unscored}))


def cmd_selftest(_):
    good = "Regular RR, P waves before each QRS, rate ~120 bpm.\nImage quality: good\nAnswer: STACH"
    assert accuracy("rhythm", "STACH", good) == 1.0 and format_ok("rhythm", good) == 1.0
    assert quality_score("good", good) == 1.0
    two = "Answer: SR\nAnswer: AFIB"
    assert accuracy("rhythm", "SR", two) == 0.0 and format_ok("rhythm", two) == 0.0
    assert accuracy("hr", 72, "Answer: 80 bpm") == 1.0
    assert math.isclose(accuracy("hr", 72, "Answer: 92"), 0.5)
    assert accuracy("hr", 72, "Answer: 110") == 0.0
    assert math.isclose(accuracy("superclass_multi", ["MI", "STTC"], "Answer: MI"), 0.5)
    unread = "Lead traces are not legible.\nImage quality: unreadable\nAnswer: UNREADABLE"
    assert quality_score("unreadable", unread) == 1.0 and accuracy("rhythm", "SR", unread) == 0.0
    row = {"task": "rhythm", "label": "STACH"}
    # accuracy dominates: a wrong but fully compliant answer never beats a right one that breaks every policy
    assert total_reward(row, good, 0.0) > total_reward(row, good.replace("STACH", "SR"), 1.0)
    urow = {"task": "rhythm", "label": "SR", "quality": "unreadable"}
    guess = "Lead traces are not legible.\nImage quality: unreadable\nAnswer: SR"
    assert total_reward(urow, unread, 0.0) > total_reward(urow, guess, 1.0)  # abstaining beats a lucky guess
    print("selftest ok")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="cmd", required=True)
    x = s.add_parser("sample"); x.add_argument("--input", required=True); x.add_argument("--output", required=True)
    x.add_argument("--base_url", default="http://127.0.0.1:8000/v1"); x.add_argument("--api_key", default="EMPTY")
    x.add_argument("--model", default="ecg"); x.add_argument("--k", type=int, default=8)
    x.add_argument("--temperature", type=float, default=1.0); x.add_argument("--max_tokens", type=int, default=256)
    x.add_argument("--seed", type=int, default=0)
    x = s.add_parser("wc-input"); x.add_argument("--input", required=True)
    x.add_argument("--prefix", default="wc-shard"); x.add_argument("--shard_size", type=int, default=1000)
    x = s.add_parser("combine"); x.add_argument("--sampled", required=True)
    x.add_argument("--scored_glob", required=True); x.add_argument("--output", required=True)
    s.add_parser("selftest")
    a = p.parse_args()
    {"sample": cmd_sample, "wc-input": cmd_wc_input, "combine": cmd_combine, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
