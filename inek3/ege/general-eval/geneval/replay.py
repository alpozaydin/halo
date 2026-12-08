"""Self-replay "general mix": base Glimmer's own answers to general prompts, as Halo SFT rows that train beside the ECG
rows, so the LoRA keeps the base model's general behaviour (reasoning at each level, answer format, tool calls).

    python -m geneval.replay --server http://localhost:8000/v1 --model glimmer-base --out replay/ --n 1000 \
        --mix gsm8k=0.2,math=0.2,ifeval_like=0.2,chat=0.25,tool=0.15 --efforts high=0.7,low=0.3 \
        --max-length 4608 --seed 0

Output (``--out``):
  replay.jsonl       kept rows, Halo SFT format (below)
  rejected.jsonl     dropped rows with the reason (audit)
  manifest.json      sources at pinned revisions, filter counts, reasoning-length distribution kept vs dropped
                     per source and effort, contamination counts, wall time, tokens

Row format, chosen to concatenate with Alp's ECG rows (team-repos/halo-private/inek3/ecg/build_dataset.py:73-97):
  prompt            JSON STRING of the conversation: one user turn, then the assistant turn with
                    content (the to=user body) and reasoning_content (the to=self body). Tool rows: the assistant turn
                    holds tool_calls [{id, type: function, function: {name, arguments: <mapping>}}] and no content;
                    the conversation ends at the call. NO system message (CONTRACT v3 item 15: the ECG rows carry
                    none, so the template's default system block, with "Reasoning strength: <level>.", is what trains).
  reasoning_effort  the level the reply was generated at, read by pilot-lora.yaml:15 reasoning_effort_field
  tools             JSON STRING of the OpenAI tools list on tool rows, null elsewhere. The recipe must set
                    ``tools_field: tools``: without it the column is not a declared column, the concatenation drops it
                    (halo/data/sources/corpus.py:200-222) and tool rows train with no tool definitions.
  source, source_id, replay_model, prompt_tokens, completion_tokens, reasoning_tokens   (metadata; the ECG rows do
                    not carry them, so Halo's schema intersection drops them at concatenation)

Why strings: corpus.py:167-197 null-fills a declared column into the entries lacking it but raises when two entries
type it differently; build_dataset.py:79 stores ``prompt`` as a JSON string; Halo parses JSON text for the
conversation and the tools (halo/data/conversation.py:25-33, halo/data/pipeline/vlm_rows.py:132-136).

Prompt sources: TRAIN splits only, each file pinned by revision and read with pyarrow/json (no Arrow cache copy).
UltraChat is streamed (only the rows used are fetched).
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import hashlib
import json
import math
import re
import statistics
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

from .serving import gs

# ---------------------------------------------------------------------------------------------------------------
# Sources (verified 2026-12-08 against the HF API: sha, file list, columns)
# ---------------------------------------------------------------------------------------------------------------
MATH_SUFFIX = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
MATH_CONFIGS = ("algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory",
                "prealgebra", "precalculus")


@dataclass(frozen=True)
class Source:
    name: str
    hf_id: str
    revision: str
    files: tuple[str, ...]
    licence: str
    note: str


SOURCES: dict[str, Source] = {s.name: s for s in [
    Source("gsm8k", "openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866",
           ("main/train-00000-of-00001.parquet",), "mit", "7,473 train questions; plain question, no format suffix"),
    Source("math", "EleutherAI/hendrycks_math", "21a5633873b6a120296cce3e2df9d5550074f4a3",
           tuple(f"{c}/train-00000-of-00001.parquet" for c in MATH_CONFIGS), "mit",
           "7,500 MATH train problems (7 subjects) + the boxed-answer suffix; MATH-500 is drawn from MATH test"),
    Source("ifeval_like", "allenai/RLVR-IFeval", "47c03c73621c4aab2b824b7818681117d662770e",
           ("data/train-00000-of-00001.parquet",), "odc-by",
           "14,973 Tulu-3 prompts with IFEval-style constraints; user turn only (ground_truth unused)"),
    Source("chat", "HuggingFaceH4/ultrachat_200k", "8049631c405ae6576f93f445c6b8166f76f5505a",
           ("train_sft",), "mit", "first user turn of train_sft, streamed"),
    Source("tool", "NousResearch/hermes-function-calling-v1", "dae3e1d28cfbcf4b915c04ea1e072030529b4bda",
           ("func-calling-singleturn.json",), "apache-2.0",
           "1,893 single-turn rows; the <tools> list of the system turn becomes OpenAI `tools`, the system turn "
           "itself is dropped, the human turn is the user message"),
    # r3 (agent F's request 6): multiple-choice prompts in the harness MCQ format (data.mcq_text), so replay also
    # trains "think, then 'Answer: X'" (the pilot bled the ECG multi-label format into MMLU-Pro: 4/60 rows "A, G").
    # Revisions read from the HF API on 2026-12-08. LICENCES NEED A TEAM CALL before use: ARC is CC-BY-SA-4.0
    # (share-alike), OpenBookQA's card names none; SciQ (CC-BY-NC-3.0, non-commercial) is left out on purpose.
    Source("mcq_arc", "allenai/ai2_arc", "210d026faf9955653af8916fad021475a3f00453",
           ("ARC-Challenge/train-00000-of-00001.parquet",), "cc-by-sa-4.0",
           "ARC-Challenge train (1,119 rows on the card); question + choices{text,label} + answerKey"),
    Source("mcq_obqa", "allenai/openbookqa", "388097ea7776314e93a529163e0fea805b8a6454",
           ("main/train-00000-of-00001.parquet",), "none on HF card",
           "OpenBookQA main train (4,957 rows on the card); question_stem + choices{text,label} + answerKey"),
]}

DEFAULT_MIX = {"gsm8k": 0.15, "math": 0.20, "ifeval_like": 0.20, "chat": 0.30, "tool": 0.15}
# r3: the default mix is unchanged (agent F owns the v2 mix); add e.g. mcq_arc=0.05,mcq_obqa=0.05 with --mix.
DEFAULT_EFFORTS = {"high": 0.7, "low": 0.3}
LEAK_MARKERS = ("<|start|>", "to=self", "<|eom|>", "<|message|>")
TOOL_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")  # no '.': the template splits names on '.' into namespaces


@dataclass
class Prompt:
    source: str
    id: str
    messages: list[dict]
    tools: list[dict] | None = None
    check_text: str = ""  # the text the contamination guard compares (template boilerplate removed)
    meta: dict = field(default_factory=dict)


def _hf(src: Source, fname: str, offline: bool) -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(src.hf_id, fname, repo_type="dataset", revision=src.revision, local_files_only=offline)


def _parquet_rows(src: Source, offline: bool) -> Iterable[tuple[str, dict]]:
    import pyarrow.parquet as pq

    for fname in src.files:
        for i, row in enumerate(pq.read_table(_hf(src, fname, offline)).to_pylist()):
            yield f"{fname.split('/')[0]}-{i}", row


def load_gsm8k(src, offline, limit=None):
    for rid, r in _parquet_rows(src, offline):
        q = r["question"].strip()
        yield Prompt(src.name, rid, [{"role": "user", "content": q}], check_text=q)


def load_math(src, offline, limit=None):
    for rid, r in _parquet_rows(src, offline):
        p = r["problem"].strip()
        yield Prompt(src.name, rid, [{"role": "user", "content": p + MATH_SUFFIX}], check_text=p,
                     meta={"level": r.get("level"), "type": r.get("type")})


def load_ifeval_like(src, offline, limit=None):
    for rid, r in _parquet_rows(src, offline):
        msgs = r["messages"]
        msgs = ast.literal_eval(msgs) if isinstance(msgs, str) else msgs  # stored as a Python repr string
        user = next((m["content"] for m in msgs if m["role"] == "user"), None)
        if not user:
            continue
        base = _strip_constraint(user, r.get("constraint") or "")  # compare the task, not the constraint wording
        yield Prompt(src.name, rid, [{"role": "user", "content": user}], check_text=base,
                     meta={"constraint_type": r.get("constraint_type"), "constraint": r.get("constraint") or ""})


_SLOT = re.compile(r"\\\{[A-Za-z_][A-Za-z0-9_]*\\\}")  # an escaped "{N}" slot inside re.escape(constraint)


def _strip_constraint(user: str, constraint: str) -> str:
    """The user text without its constraint sentence. RLVR-IFeval stores the constraint as a template
    ("at least {N} placeholders"); each {slot} matches any filled-in value."""
    if not constraint:
        return user
    pattern = _SLOT.sub(lambda m: r".+?", re.escape(constraint.strip()))
    return re.sub(pattern, " ", user, flags=re.DOTALL)


def load_chat(src, offline, limit=None):
    """Streamed: only as many rows as asked for are fetched (limit); never a whole 244 MB shard."""
    import datasets

    ds = datasets.load_dataset(src.hf_id, split=src.files[0], streaming=True, revision=src.revision)
    for n, r in enumerate(ds):
        if limit is not None and n >= limit:
            break
        first = (r.get("messages") or [{}])[0]
        text = first.get("content") if first.get("role") == "user" else r.get("prompt")
        if text and text.strip():
            yield Prompt(src.name, str(r["prompt_id"]), [{"role": "user", "content": text.strip()}],
                         check_text=text)


def parse_hermes_tools(system: str) -> list[dict] | None:
    # The system text names "<tools> </tools> XML tags" in prose first; the list is in the LAST <tools> block.
    blocks = [b.strip() for b in re.findall(r"<tools>(.*?)</tools>", system, re.DOTALL) if b.strip()]
    if not blocks:
        return None
    raw = blocks[-1]
    try:
        tools = json.loads(raw)
    except json.JSONDecodeError:
        try:
            tools = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            return None
    if isinstance(tools, dict):
        tools = [tools]
    out = []
    for t in tools if isinstance(tools, list) else []:
        fn = t.get("function", t) if isinstance(t, dict) else None
        if not isinstance(fn, dict) or not TOOL_NAME_RE.match(str(fn.get("name", ""))):
            return None
        params = fn.get("parameters") or {"type": "object", "properties": {}}
        if not isinstance(params, dict):
            return None
        out.append({"type": "function", "function": {"name": fn["name"], "description": fn.get("description", ""),
                                                     "parameters": params}})
    return out or None


def load_tool(src, offline, limit=None):
    data = json.loads(Path(_hf(src, src.files[0], offline)).read_text())
    for r in data:
        conv = r["conversations"]
        system = next((c["value"] for c in conv if c["from"] == "system"), "")
        human = next((c["value"] for c in conv if c["from"] == "human"), None)
        tools = parse_hermes_tools(system)
        if not human or not tools:
            continue
        yield Prompt(src.name, str(r["id"]), [{"role": "user", "content": human.strip()}], tools=tools,
                     check_text=human, meta={"category": r.get("category")})


def mcq_prompt(src_name: str, rid: str, question: str, choices: dict) -> Prompt | None:
    """One MCQ row -> a Prompt in exactly the eval's format (geneval.data.mcq_text: "Answer: X" on the last line).
    Options are kept in the source order; rows whose labels are not A.. in order are re-lettered by position."""
    from .data import mcq_text

    texts = list((choices or {}).get("text") or [])
    q = (question or "").strip()
    if len(texts) < 2 or not q:
        return None
    return Prompt(src_name, rid, [{"role": "user", "content": mcq_text(q, [str(t) for t in texts])}], check_text=q,
                  meta={"n_options": len(texts)})


def load_mcq_arc(src, offline, limit=None):
    for rid, r in _parquet_rows(src, offline):
        p = mcq_prompt(src.name, str(r.get("id") or rid), r.get("question"), r.get("choices"))
        if p:
            yield p


def load_mcq_obqa(src, offline, limit=None):
    for rid, r in _parquet_rows(src, offline):
        p = mcq_prompt(src.name, str(r.get("id") or rid), r.get("question_stem"), r.get("choices"))
        if p:
            yield p


LOADERS: dict[str, Callable] = {"gsm8k": load_gsm8k, "math": load_math, "ifeval_like": load_ifeval_like,
                                "chat": load_chat, "tool": load_tool, "mcq_arc": load_mcq_arc,
                                "mcq_obqa": load_mcq_obqa}


# ---------------------------------------------------------------------------------------------------------------
# Contamination guard: 13-gram word overlap with the eval prompts
# ---------------------------------------------------------------------------------------------------------------
NGRAM = 13
EVAL_BENCHES = ("ifeval", "gsm8k", "math500", "mmlu", "mmlu_pro", "bfcl")
BOILERPLATE_DF = 5  # an n-gram in >= 5 eval prompts is prompt template / constraint wording, not content


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def ngrams(text: str, n: int = NGRAM) -> set[tuple[str, ...]]:
    w = _words(text)
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def _mask_digits(gram: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(re.sub(r"\d", "#", w) for w in gram)


def _item_text(item) -> str:
    parts = []
    for m in item.messages:
        c = m.get("content")
        if isinstance(c, str):
            parts.append(c)
        elif isinstance(c, list):
            parts += [p.get("text", "") for p in c if p.get("type") == "text"]
    return "\n".join(parts)


def eval_ngram_index(benches: Iterable[str] = EVAL_BENCHES) -> tuple[set, dict]:
    """13-grams of every eval prompt of the named benches (whole split, not just our subset)."""
    from .config import BENCHES
    from .data import load_items

    df: Counter = Counter()
    counts = {}
    for b in benches:
        items = load_items(BENCHES[b], "full") if b == "bfcl" else load_items(BENCHES[b], "full", n=10 ** 9)
        counts[b] = len(items)
        for it in items:
            df.update(ngrams(_item_text(it)))
    index = {g for g, c in df.items() if c < BOILERPLATE_DF}
    return index, {"eval_items": counts, "ngrams": len(index), "boilerplate_ngrams_ignored": len(df) - len(index)}


# r3 (agent F's request 6): an exact match of the normalised question stem against MMLU and MMLU-Pro, on top of the
# 13-gram guard. Short MCQ stems (ARC/OBQA questions are often < 13 words) can never produce a 13-gram hit.
STEM_BENCHES = ("mmlu", "mmlu_pro")


def norm_stem(text: str) -> str:
    return " ".join(_words(text))


def mcq_stem(item_text: str) -> str:
    """The question of an eval MCQ prompt (data.mcq_text: header, blank line, question, blank line, options)."""
    head, sep, rest = item_text.partition("\n\n")
    if not sep:
        return item_text
    cut = rest.rfind("\n\nA) ")
    return rest[:cut] if cut >= 0 else rest


def eval_stem_index(benches: Iterable[str] = STEM_BENCHES, items_by_bench: dict | None = None) -> set[str]:
    from .config import BENCHES
    from .data import load_items

    out: set[str] = set()
    for b in benches:
        items = (items_by_bench or {}).get(b)
        if items is None:
            items = load_items(BENCHES[b], "full", n=10 ** 9)
        out.update(norm_stem(mcq_stem(_item_text(it))) for it in items)
    out.discard("")
    return out


# ---------------------------------------------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------------------------------------------
def _h(*parts) -> str:
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()


def parse_shares(spec: str | dict) -> dict[str, float]:
    if isinstance(spec, dict):
        shares = dict(spec)
    else:
        shares = {k.strip(): float(v) for k, v in (kv.split("=") for kv in spec.split(",") if kv.strip())}
    tot = sum(shares.values())
    if tot <= 0:
        raise ValueError(f"empty share spec {spec!r}")
    return {k: v / tot for k, v in shares.items()}


def quotas(n: int, shares: dict[str, float]) -> dict[str, int]:
    """Largest-remainder rounding, so the quotas sum to n exactly."""
    raw = {k: n * v for k, v in shares.items()}
    q = {k: int(math.floor(v)) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: -(raw[k] - q[k]))[: n - sum(q.values())]:
        q[k] += 1
    return q


def select_prompts(source: str, n: int, seed: int, index: set | None, offline: bool, stats: dict,
                   oversample: float = 1.3, stems: set | None = None) -> list[Prompt]:
    """``ceil(n * oversample)`` prompts in seeded hash order, skipping contaminated ones (the spare covers rows the
    output filters drop). UltraChat is streamed, so only the first 5x the need is read and hashed."""
    src = SOURCES[source]
    want = math.ceil(n * oversample)
    limit = max(want * 5, 200) if source == "chat" else None
    pool = list(LOADERS[source](src, offline, limit))
    stats["pool"] = len(pool)
    pool.sort(key=lambda p: _h(source, p.id, seed))
    shared_norm: set = set()
    if index is not None and source == "ifeval_like":
        # IFEval-style constraint wording ("The response must contain at least 3 placeholders represented by square
        # brackets, such as [address]") is shared by design between RLVR-IFeval and IFEval: it names the instruction
        # type, not the task. A hit whose 13-gram, digits masked, occurs in any RLVR constraint text is ignored, so
        # only the task text can flag a row.
        shared_norm = {_mask_digits(g) for p in pool
                       for g in ngrams(re.sub(r"\{[A-Za-z_]\w*\}", "0", p.meta.get("constraint", "")))}
    out, contaminated = [], []
    for p in pool:
        if len(out) >= want:
            break
        if stems and norm_stem(p.check_text) in stems:  # r3: exact stem match (MMLU / MMLU-Pro)
            contaminated.append(p.id)
            stats["stem_matches"] = stats.get("stem_matches", 0) + 1
            continue
        if index is not None:
            hits = ngrams(p.check_text) & index
            if shared_norm:
                hits = {g for g in hits if _mask_digits(g) not in shared_norm}
            if hits:
                contaminated.append(p.id)
                continue
        out.append(p)
    stats["contaminated_skipped"] = len(contaminated)
    stats["contaminated_examples"] = contaminated[:10]
    stats["selected"] = len(out)
    return out


def assign_efforts(prompts: list[Prompt], shares: dict[str, float]) -> dict[str, str]:
    """Levels along the selection order, spread evenly (each prefix of the order holds every level within one row of
    its share), so the oversampled candidates of every (source, level) cell come from the whole hash order."""
    out, given = {}, Counter()
    for i, p in enumerate(prompts):
        level = max(shares, key=lambda lv: (i + 1) * shares[lv] - given[lv])
        given[level] += 1
        out[p.id] = level
    return out


# ---------------------------------------------------------------------------------------------------------------
# Rows and filters
# ---------------------------------------------------------------------------------------------------------------
def estimate_prompt_tokens(p: Prompt) -> int:
    """A deliberate over-estimate (chars/3 + the default system block) used only to cap max_tokens before the
    request; the length filter itself uses the server's measured usage."""
    chars = sum(len(m["content"]) for m in p.messages) + (len(json.dumps(p.tools)) if p.tools else 0)
    return 120 + chars // 3 + (600 if p.tools else 0)


def build_row(p: Prompt, level: str, resp: dict, model: str) -> dict:
    if p.tools and resp.get("tool_calls"):
        calls = [{"id": "call_" + _h(p.id, i, c["name"])[:16], "type": "function",
                  "function": {"name": c["name"], "arguments": c["arguments"]}}
                 for i, c in enumerate(resp.get("tool_calls") or [])]
        assistant = {"role": "assistant", "tool_calls": calls}
    else:
        assistant = {"role": "assistant", "content": resp.get("content") or ""}
    if resp.get("reasoning"):
        assistant["reasoning_content"] = resp["reasoning"]
    conv = [*p.messages, assistant]
    return {
        "prompt": json.dumps(conv, ensure_ascii=False),
        "reasoning_effort": level,
        "tools": json.dumps(p.tools, ensure_ascii=False) if p.tools else None,
        "source": p.source,
        "source_id": p.id,
        "replay_model": model,
        "prompt_tokens": resp.get("prompt_tokens"),
        "completion_tokens": resp.get("completion_tokens"),
        "reasoning_tokens": resp.get("reasoning_tokens"),
    }


def keeps_nocall(p: Prompt, share: float, seed: int = 0) -> bool:
    """r3: whether a tool prompt that base answered in prose (no call) is kept: a fixed, seeded share of prompts."""
    return share > 0 and int(_h("nocall", p.source, p.id, seed)[:8], 16) / 0xFFFFFFFF < share


def reject_reason(p: Prompt, resp: dict, max_length: int, margin: int = 64, keep_nocall_share: float = 0.0,
                  seed: int = 0) -> str | None:
    """The first filter a reply fails, or None. Order: error, truncation, over-length, empty, leak, tool shape.
    r3: with keep_nocall_share > 0 that share of tool prompts answered in prose is kept (agent F: always-call rows
    teach "always call"; base itself answers some tool prompts without a call)."""
    fr = resp.get("finish_reason")
    if fr == "error":
        return "error"
    if fr == "length":
        return "length_capped"  # stopped at max_tokens: the full turn would not fit max_length either
    total = (resp.get("prompt_tokens") or 0) + (resp.get("completion_tokens") or 0)
    if total > max_length - margin:
        return "over_max_length"
    content = resp.get("content") or ""
    if any(m in content for m in LEAK_MARKERS) or any(m in (resp.get("reasoning") or "") for m in ("<|start|>",)):
        return "channel_leak"
    if p.tools:
        calls = resp.get("tool_calls") or []
        if not calls:
            if content.strip() and keeps_nocall(p, keep_nocall_share, seed):
                return None
            return "tool_no_call"  # a prose answer to a tool prompt: kept out (the tool rows teach the call shape)
        if any(not isinstance(c.get("arguments"), dict) for c in calls):
            return "tool_args_not_json"
        names = {t["function"]["name"] for t in p.tools}
        if any(c.get("name") not in names for c in calls):
            return "tool_unknown_name"
        return None
    if not content.strip():
        return "empty_content"
    return None


def _dist(xs: list[float]) -> dict:
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return {"n": 0}
    q = lambda f: xs[min(len(xs) - 1, int(f * (len(xs) - 1) + 0.5))]  # noqa: E731
    return {"n": len(xs), "mean": round(statistics.fmean(xs), 1), "median": q(0.5), "p90": q(0.9), "max": xs[-1]}


def _reasoning_len(resp: dict) -> float | None:
    if resp.get("reasoning_tokens") is not None:
        return resp["reasoning_tokens"]
    r = resp.get("reasoning")
    return round(len(r) / 4) if r else 0  # chars/4 fallback when the server reports no reasoning_tokens


# ---------------------------------------------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------------------------------------------
async def generate(args) -> dict:
    from .client import VLLMClient
    from .serving import general_request

    t0 = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    mix = parse_shares(args.mix)
    efforts = parse_shares(args.efforts)
    unknown = set(mix) - set(SOURCES)
    if unknown:
        raise SystemExit(f"unknown sources {sorted(unknown)}; known {sorted(SOURCES)}")
    q = quotas(args.n, mix)
    manifest: dict[str, Any] = {
        "args": {k: v for k, v in vars(args).items()}, "mix": mix, "efforts": efforts, "quotas": q,
        "sources": {k: {"hf_id": s.hf_id, "revision": s.revision, "files": s.files, "licence": s.licence,
                        "note": s.note} for k, s in SOURCES.items() if k in mix},
        "row_format": "Halo SFT: prompt (JSON string, no system turn), reasoning_effort, tools (JSON string|null)",
    }
    t_idx = time.time()
    index, idx_info = (None, {"skipped": True}) if args.no_contamination_check else eval_ngram_index()
    stems = None
    if not args.no_contamination_check and any(k.startswith("mcq_") for k in parse_shares(args.mix)):
        stems = eval_stem_index()
        idx_info["mcq_stems"] = len(stems)
    manifest["contamination_index"] = {**idx_info, "seconds": round(time.time() - t_idx, 1)}

    selected: dict[str, list[Prompt]] = {}
    manifest["selection"] = {}
    for s, k in q.items():
        st: dict = {}
        selected[s] = select_prompts(s, k, args.seed, index, args.offline, st, args.oversample,
                                     stems=stems if s.startswith("mcq_") else None) if k else []
        manifest["selection"][s] = st
    level_of = {}
    for s, ps in selected.items():
        for pid, lvl in assign_efforts(ps, efforts).items():
            level_of[(s, pid)] = lvl

    client = VLLMClient(args.server, args.api_key, args.concurrency)
    served = await client.models()
    if args.model not in served:
        raise SystemExit(f"{args.server} does not serve {args.model!r}; it serves {served}")

    kept_n = Counter()
    reasons: dict[tuple, Counter] = defaultdict(Counter)
    rlen: dict[tuple, dict[str, list]] = defaultdict(lambda: {"kept": [], "dropped_length": [], "all": []})
    tokens = Counter()

    async def one(p: Prompt):
        level = level_of[(p.source, p.id)]
        cap = args.gen_max_tokens or max(256, args.max_length - args.margin - estimate_prompt_tokens(p))
        body = general_request(args.model, p.messages, tools=p.tools, max_tokens=cap,
                               seed=gs.request_seed(args.seed, "replay", p.source, p.id), effort=level,
                               sampling="recommended")
        return p, level, cap, await client.complete(body)

    # Requests are interleaved on the server, but which rows are KEPT never depends on arrival order (fast, short
    # replies would otherwise fill the quotas first): per (source, level) cell, the first quota rows in the seeded
    # selection order that pass the filters are kept; later passing rows are "spare_unused".
    jobs = [p for s in selected for p in selected[s]]
    jobs.sort(key=lambda p: _h("order", p.id, args.seed))
    t_gen = time.time()
    results: dict[tuple[str, str], tuple] = {}
    for coro in asyncio.as_completed([one(p) for p in jobs]):
        p, level, cap, resp = await coro
        results[(p.source, p.id)] = (level, cap, resp)
    await client.aclose()
    gen_s = time.time() - t_gen

    cell_quota = {(s, lv): k for s in q for lv, k in quotas(q[s], efforts).items()}
    cell_kept = Counter()
    with (out / "replay.jsonl").open("w") as f_keep, (out / "rejected.jsonl").open("w") as f_rej:
        for s, ps in selected.items():
            for p in ps:  # seeded selection order
                level, cap, resp = results[(s, p.id)]
                key = (s, level)
                tokens["prompt"] += resp.get("prompt_tokens") or 0
                tokens["completion"] += resp.get("completion_tokens") or 0
                tokens["requests"] += 1
                rl = _reasoning_len(resp)
                rlen[key]["all"].append(rl)
                why = reject_reason(p, resp, args.max_length, args.margin,
                                    getattr(args, "keep_nocall_share", 0.0), args.seed)
                if why is None and cell_kept[key] >= cell_quota.get(key, 0):
                    why = "spare_unused"
                if why is None:
                    if not resp.get("reasoning"):
                        reasons[key]["kept_without_reasoning"] += 1  # logged, not dropped
                    cell_kept[key] += 1
                    kept_n[s] += 1
                    rlen[key]["kept"].append(rl)
                    f_keep.write(json.dumps(build_row(p, level, resp, args.model), ensure_ascii=False) + "\n")
                    continue
                reasons[key][why] += 1
                if why in ("length_capped", "over_max_length"):
                    rlen[key]["dropped_length"].append(rl)
                f_rej.write(json.dumps({"source": s, "source_id": p.id, "reasoning_effort": level, "reason": why,
                                        "finish_reason": resp.get("finish_reason"), "max_tokens": cap,
                                        "prompt_tokens": resp.get("prompt_tokens"),
                                        "completion_tokens": resp.get("completion_tokens"),
                                        "reasoning_tokens": rl, "error": resp.get("error")}) + "\n")
    manifest["cell_shortfall"] = {f"{s}/{lv}": k - cell_kept[(s, lv)] for (s, lv), k in cell_quota.items()
                                  if cell_kept[(s, lv)] < k}

    manifest["kept"] = dict(kept_n)
    manifest["kept_total"] = sum(kept_n.values())
    manifest["shortfall"] = {s: q[s] - kept_n[s] for s in q if kept_n[s] < q[s]}
    manifest["filters"] = {f"{s}/{lvl}": dict(c) for (s, lvl), c in sorted(reasons.items())}
    manifest["reasoning_tokens"] = {f"{s}/{lvl}": {k: _dist(v) for k, v in d.items()}
                                    for (s, lvl), d in sorted(rlen.items())}
    manifest["length_selection_bias"] = {
        f"{s}/{lvl}": {"median_all": _dist(d["all"]).get("median"), "median_kept": _dist(d["kept"]).get("median"),
                       "share_dropped_for_length": round(len(d["dropped_length"]) / max(1, len(d["all"])), 3)}
        for (s, lvl), d in sorted(rlen.items())}
    manifest["tokens"] = dict(tokens)
    manifest["wall_s"] = {"total": round(time.time() - t0, 1), "generation": round(gen_s, 1),
                          "requests_per_s": round(tokens["requests"] / gen_s, 1) if gen_s else None}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    print(f"[replay] kept {manifest['kept_total']}/{args.n} in {gen_s:.0f}s; shortfall {manifest['shortfall']}; "
          f"tokens {dict(tokens)}", flush=True)
    return manifest


# ---------------------------------------------------------------------------------------------------------------
# Checks without torch: render a row with Halo's template (jinja2, as transformers renders chat templates)
# ---------------------------------------------------------------------------------------------------------------
def render_row(row: dict, template_path: str, add_generation_prompt: bool = False) -> str:
    """The text Halo's SFT render produces for ``row`` (modulo the image placeholder expansion), using the same
    template variables Halo passes: the row's ``reasoning_effort`` and parsed ``tools`` (conversation.py:186-198).
    Jinja settings follow transformers' chat-template renderer (sandboxed, trim_blocks, lstrip_blocks, a tojson that
    does not HTML-escape, raise_exception)."""
    from jinja2.ext import loopcontrols
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def raise_exception(msg):
        raise ValueError(msg)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols])
    env.filters["tojson"] = lambda x, indent=None, ensure_ascii=False, separators=None, sort_keys=False: json.dumps(
        x, indent=indent, ensure_ascii=ensure_ascii, separators=separators, sort_keys=sort_keys)
    env.globals["raise_exception"] = raise_exception
    tmpl = env.from_string(Path(template_path).read_text())
    conv = json.loads(row["prompt"]) if isinstance(row["prompt"], str) else row["prompt"]
    kwargs: dict[str, Any] = {"messages": conv, "bos_token": "<|begin_of_text|>",
                              "add_generation_prompt": add_generation_prompt}
    if row.get("reasoning_effort"):
        kwargs["reasoning_effort"] = row["reasoning_effort"]
    tools = row.get("tools")
    if tools:
        kwargs["tools"] = json.loads(tools) if isinstance(tools, str) else tools
    return tmpl.render(**kwargs)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", default="http://localhost:8000/v1")
    ap.add_argument("--api-key", default="EMPTY")
    ap.add_argument("--model", default=gs.BASE_NAME, help="the BASE model's served name (self-replay)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, required=True, help="rows to keep")
    ap.add_argument("--mix", default=",".join(f"{k}={v}" for k, v in DEFAULT_MIX.items()))
    ap.add_argument("--efforts", default=",".join(f"{k}={v}" for k, v in DEFAULT_EFFORTS.items()))
    ap.add_argument("--max-length", type=int, default=4608, help="the recipe's max_length (pilot-lora.yaml)")
    ap.add_argument("--margin", type=int, default=64, help="tokens kept free under max_length")
    ap.add_argument("--gen-max-tokens", type=int, default=None,
                    help="override the per-request cap (default max_length - margin - estimated prompt); a larger "
                         "cap measures the uncapped reasoning-length distribution")
    ap.add_argument("--oversample", type=float, default=1.3)
    ap.add_argument("--concurrency", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--offline", action="store_true", help="use only locally cached source files")
    ap.add_argument("--no-contamination-check", action="store_true")
    ap.add_argument("--keep-nocall-share", type=float, default=0.0,
                    help="r3: share of tool prompts answered without a call that are kept (default 0 = r2)")
    args = ap.parse_args(argv)
    asyncio.run(generate(args))


if __name__ == "__main__":
    main()
