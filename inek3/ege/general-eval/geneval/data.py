"""Loaders: one HF row -> one Item (OpenAI-format messages, optional tools, gold answer, metadata).

Rows come from `datasets.load_dataset(hf_id, config, split=..., revision=<pinned sha>)`, except BFCL, whose JSON-lines
files are fetched one by one with `hf_hub_download` at the pinned sha. The row -> Item functions (`ROW_TO_ITEM`) are
pure, so tests feed them rows without a network or a GPU.

Subsets are deterministic: items are ordered by sha256("<bench>|<id>") and the first n are kept (per stratum where the
bench is stratified). The choice depends on neither the model nor the seed, and the quick subset is always contained
in the full one.
"""

from __future__ import annotations

import ast
import base64
import hashlib
import io
import json
import random
import string
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

from .config import Bench

LETTERS = string.ascii_uppercase


@dataclass
class Item:
    bench: str
    id: str
    messages: list[dict]
    gold: Any
    tools: list[dict] | None = None
    meta: dict = field(default_factory=dict)


def _hkey(bench: str, item_id: str) -> str:
    return hashlib.sha256(f"{bench}|{item_id}".encode()).hexdigest()


def select_subset(items: list[Item], n: int, stratum: Callable[[Item], str] | None = None,
                  per_stratum: dict[str, int] | None = None) -> list[Item]:
    """Deterministic subset. Without strata: the n items with the smallest hash. With strata: `per_stratum[s]` items
    from each stratum if given, else an equal share of n (capped by the stratum's size, the remainder spread over the
    strata that still have items, in hash order)."""
    ordered = sorted(items, key=lambda it: _hkey(it.bench, it.id))
    if stratum is None:
        return ordered[:n]
    groups: dict[str, list[Item]] = {}
    for it in ordered:
        groups.setdefault(stratum(it), []).append(it)
    if per_stratum is not None:
        out = []
        for s, k in per_stratum.items():
            out.extend(groups.get(s, [])[:k])
        return out
    keys = sorted(groups)
    quota = {s: 0 for s in keys}
    left = min(n, len(ordered))
    while left > 0:
        open_strata = [s for s in keys if quota[s] < len(groups[s])]
        if not open_strata:
            break
        share = max(1, left // len(open_strata))
        for s in open_strata:
            take = min(share, len(groups[s]) - quota[s], left)
            quota[s] += take
            left -= take
            if left == 0:
                break
    return [it for s in keys for it in groups[s][: quota[s]]]


# r3: stratified --limit. r2's run.py took items[:limit] of a list that select_subset groups by stratum in sorted
# order, so --limit 20 gave 20 MMLU-Pro "biology" items, 20 BFCL "simple" items and the first MMLU subject only
# (Neon review; 2026-12-08 probe). limit_items spreads the N items over the strata instead.
#   primary stratum  one item per stratum in turn (round robin); strata ordered by sha256(limit_seed|bench|stratum),
#                    so a small N samples different strata, not the alphabetically first ones
#   secondary key    inside a stratum, items cycle over the secondary values (MATH-500: level inside subject)
#   inside a cell    sha256(limit_seed|bench|id) order
# The choice depends on the item list, the bench and limit_seed only: never on the model, the sampling seed or
# --seed-offset, so base, LoRA and the noise-floor run score the same items (pair_rows pairs by id).
LIMIT_STRATA: dict[str, tuple[str, ...]] = {
    "mmlu": ("subject",),
    "mmlu_pro": ("category",),
    "bfcl": ("category",),
    "math500": ("subject", "level"),
    "mmmu_val": ("subject",),
    "mmmu_pro": ("subject",),
    "global_mmlu_tr": ("subject_category",),
}


def _skey(limit_seed: int, bench: str, x: str) -> str:
    return hashlib.sha256(f"{limit_seed}|{bench}|{x}".encode()).hexdigest()


def _round_robin(groups: list[list[Item]]) -> list[Item]:
    out, i = [], 0
    while any(i < len(g) for g in groups):
        out.extend(g[i] for g in groups if i < len(g))
        i += 1
    return out


def limit_items(items: list[Item], n: int | None, bench: str, limit_seed: int = 0,
                keys: tuple[str, ...] | None = None) -> list[Item]:
    """The first n items of a stratified, deterministic order (see LIMIT_STRATA above). n None/0 keeps all."""
    if not n or n >= len(items):
        return list(items)
    keys = LIMIT_STRATA.get(bench, ()) if keys is None else keys
    by_id = lambda it: _skey(limit_seed, bench, it.id)  # noqa: E731
    if not keys:
        return sorted(items, key=by_id)[:n]
    val = lambda it, k: str(it.meta.get(k, ""))  # noqa: E731
    primary: dict[str, list[Item]] = {}
    for it in items:
        primary.setdefault(val(it, keys[0]), []).append(it)
    ordered_strata = []
    for s in sorted(primary, key=lambda s: _skey(limit_seed, bench, "stratum:" + s)):
        cell = sorted(primary[s], key=by_id)
        if len(keys) > 1:
            sub: dict[str, list[Item]] = {}
            for it in cell:
                sub.setdefault("|".join(val(it, k) for k in keys[1:]), []).append(it)
            cell = _round_robin([sub[v] for v in sorted(sub, key=lambda v: _skey(limit_seed, bench, "sub:" + v))])
        ordered_strata.append(cell)
    return _round_robin(ordered_strata)[:n]


def strata_counts(items: list[Item], bench: str) -> dict[str, int]:
    keys = LIMIT_STRATA.get(bench, ())
    out: dict[str, int] = {}
    for it in items:
        k = "|".join(str(it.meta.get(x, "")) for x in keys) if keys else "all"
        out[k] = out.get(k, 0) + 1
    return dict(sorted(out.items()))


# ---------------------------------------------------------------------------------------------------------------
# Prompt helpers
# ---------------------------------------------------------------------------------------------------------------
MCQ_PROMPT_EN = (
    "Answer the following multiple-choice question. Think it through, then give your final answer on the last "
    "line in the form 'Answer: X', where X is one of {letters}.\n\n{question}\n\n{options}"
)
MCQ_PROMPT_TR = (
    "Aşağıdaki çoktan seçmeli soruyu yanıtlayın. Düşünün, sonra son satırda yanıtınızı 'Cevap: X' biçiminde verin; "
    "X şunlardan biri olmalı: {letters}.\n\n{question}\n\n{options}"
)
MATH_SUFFIX = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
SHORT_ANSWER_SUFFIX = {
    "chartqa": "\nAnswer the question with a single word or number. Give the final answer on the last line as "
               "'Answer: <answer>'.",
    "docvqa": "\nAnswer with a word or a short phrase taken from the document. Give the final answer on the last line "
              "as 'Answer: <answer>'.",
}


def format_options(options: list[str]) -> str:
    return "\n".join(f"{LETTERS[i]}) {opt}" for i, opt in enumerate(options))


def mcq_text(question: str, options: list[str], lang: str = "en") -> str:
    letters = ", ".join(LETTERS[: len(options)])
    tmpl = MCQ_PROMPT_TR if lang == "tr" else MCQ_PROMPT_EN
    return tmpl.format(letters=letters, question=question.strip(), options=format_options(options))


def user(content: Any) -> list[dict]:
    return [{"role": "user", "content": content}]


def _maybe_literal(v: Any) -> Any:
    """Some datasets store lists as their Python repr ("['a', 'b']")."""
    if isinstance(v, str) and v[:1] in "[{":
        try:
            return ast.literal_eval(v)
        except (ValueError, SyntaxError):
            return v
    return v


def image_part(img: Any) -> dict | None:
    """An OpenAI `image_url` part from a PIL image, a {'bytes': ...} dict, or a URL ({'src': ...} or a string)."""
    if img is None or img == "None":
        return None
    if isinstance(img, dict):
        if img.get("bytes"):
            return {"type": "image_url", "image_url": {"url": _data_url(img["bytes"])}}
        url = img.get("src") or img.get("url") or img.get("path")
        return {"type": "image_url", "image_url": {"url": url}} if url else None
    if isinstance(img, str):
        return {"type": "image_url", "image_url": {"url": img}}
    if hasattr(img, "save"):  # PIL.Image
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="PNG")
        return {"type": "image_url", "image_url": {"url": _data_url(buf.getvalue())}}
    raise TypeError(f"unsupported image value {type(img)}")


def _data_url(raw: bytes) -> str:
    if raw[:3] == b"\xff\xd8\xff":
        mime = "image/jpeg"
    elif raw[:8] == b"\x89PNG\r\n\x1a\n":
        mime = "image/png"
    elif raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        mime = "image/webp"
    elif raw[:6] in (b"GIF87a", b"GIF89a"):
        mime = "image/gif"
    else:
        mime = "application/octet-stream"
    return f"data:{mime};base64,{base64.b64encode(raw).decode()}"


# ---------------------------------------------------------------------------------------------------------------
# Row -> Item, one function per bench
# ---------------------------------------------------------------------------------------------------------------
def ifeval_item(row: dict, idx: int) -> Item:
    kwargs = _maybe_literal(row["kwargs"])
    ids = _maybe_literal(row["instruction_id_list"])
    return Item("ifeval", str(row["key"]), user(row["prompt"]),
                gold={"instruction_id_list": list(ids), "kwargs": list(kwargs), "prompt": row["prompt"]})


def ifbench_item(row: dict, idx: int) -> Item:
    it = ifeval_item(row, idx)
    it.bench = "ifbench"
    return it


def mmlu_pro_item(row: dict, idx: int) -> Item:
    options = [o for o in _maybe_literal(row["options"]) if str(o).strip() and str(o).strip() != "N/A"]
    gold = LETTERS[int(row["answer_index"])]
    return Item("mmlu_pro", str(row["question_id"]), user(mcq_text(row["question"], options)), gold=gold,
                meta={"category": row["category"], "n_options": len(options)})


def gpqa_item(row: dict, idx: int) -> Item:
    item_id = str(row.get("Record ID") or idx)
    choices = [row["Correct Answer"], row["Incorrect Answer 1"], row["Incorrect Answer 2"], row["Incorrect Answer 3"]]
    choices = [str(c).strip() for c in choices]
    order = list(range(4))
    random.Random(_hkey("gpqa_diamond", item_id)).shuffle(order)  # fixed per item, never per seed
    options = [choices[i] for i in order]
    gold = LETTERS[order.index(0)]
    return Item("gpqa_diamond", item_id, user(mcq_text(row["Question"], options)), gold=gold,
                meta={"domain": row.get("High-level domain")})


def gsm8k_item(row: dict, idx: int) -> Item:
    final = row["answer"].split("####")[-1].strip().replace(",", "")
    return Item("gsm8k", f"test-{idx}", user(row["question"].strip() + MATH_SUFFIX), gold=final)


def math500_item(row: dict, idx: int) -> Item:
    return Item("math500", row["unique_id"], user(row["problem"].strip() + MATH_SUFFIX), gold=row["answer"],
                meta={"level": row.get("level"), "subject": row.get("subject")})


def aime_item(row: dict, idx: int) -> Item:
    return Item("aime2026", str(row["problem_idx"]), user(row["problem"].strip() + MATH_SUFFIX),
                gold=str(row["answer"]).strip())


def mmmu_pro_item(row: dict, idx: int) -> Item:
    options = list(_maybe_literal(row["options"]))
    parts = [p for p in (image_part(row.get(f"image_{k}")) for k in range(1, 8)) if p is not None]
    text = mcq_text(row["question"], options)
    return Item("mmmu_pro", str(row["id"]), user(parts + [{"type": "text", "text": text}]), gold=row["answer"],
                meta={"subject": row.get("subject"), "n_images": len(parts), "n_options": len(options)})


def chartqa_item(row: dict, idx: int) -> Item:
    label = _maybe_literal(row["label"])
    golds = [str(x) for x in (label if isinstance(label, list) else [label])]
    text = row["query"].strip() + SHORT_ANSWER_SUFFIX["chartqa"]
    return Item("chartqa", f"test-{idx}", user([image_part(row["image"]), {"type": "text", "text": text}]),
                gold=golds, meta={"human": str(row.get("human_or_machine")) == "0"})


def docvqa_item(row: dict, idx: int) -> Item:
    answers = [str(a) for a in _maybe_literal(row["answers"])]
    text = row["question"].strip() + SHORT_ANSWER_SUFFIX["docvqa"]
    return Item("docvqa", str(row["questionId"]), user([image_part(row["image"]), {"type": "text", "text": text}]),
                gold=answers)


def mmlu_item(row: dict, idx: int) -> Item:
    options = [str(c) for c in _maybe_literal(row["choices"])]
    return Item("mmlu", f"test-{idx}", user(mcq_text(row["question"], options)), gold=LETTERS[int(row["answer"])],
                meta={"subject": row["subject"], "n_options": len(options)})


def mmmu_val_item(row: dict, idx: int) -> Item:
    """MMMU validation, multiple-choice rows. Images first, then the question (its '<image k>' tags kept as text)."""
    options = [str(o) for o in _maybe_literal(row["options"])]
    parts = [p for p in (image_part(row.get(f"image_{k}")) for k in range(1, 8)) if p is not None]
    text = mcq_text(row["question"], options)
    return Item("mmmu_val", str(row["id"]), user(parts + [{"type": "text", "text": text}]), gold=str(row["answer"]),
                meta={"subject": str(row["id"]).split("_", 1)[-1].rsplit("_", 1)[0],
                      "n_images": len(parts), "n_options": len(options)})


def global_mmlu_tr_item(row: dict, idx: int) -> Item:
    options = [row["option_a"], row["option_b"], row["option_c"], row["option_d"]]
    return Item("global_mmlu_tr", str(row["sample_id"]), user(mcq_text(row["question"], options, lang="tr")),
                gold=str(row["answer"]).strip(), meta={"subject_category": row.get("subject_category")})


ROW_TO_ITEM: dict[str, Callable[[dict, int], Item]] = {
    "ifeval": ifeval_item,
    "ifbench": ifbench_item,
    "mmlu_pro": mmlu_pro_item,
    "gpqa_diamond": gpqa_item,
    "gsm8k": gsm8k_item,
    "math500": math500_item,
    "aime2026": aime_item,
    "mmmu_pro": mmmu_pro_item,
    "chartqa": chartqa_item,
    "docvqa": docvqa_item,
    "global_mmlu_tr": global_mmlu_tr_item,
    "mmlu": mmlu_item,
    "mmmu_val": mmmu_val_item,
}

# The id each loader gives a row, readable without decoding images, so a subset is chosen before any image is.
ID_OF: dict[str, Callable[[dict, int], str]] = {
    "ifeval": lambda r, i: str(r["key"]),
    "ifbench": lambda r, i: str(r["key"]),
    "mmlu_pro": lambda r, i: str(r["question_id"]),
    "gpqa_diamond": lambda r, i: str(r.get("Record ID") or i),
    "gsm8k": lambda r, i: f"test-{i}",
    "math500": lambda r, i: r["unique_id"],
    "aime2026": lambda r, i: str(r["problem_idx"]),
    "mmmu_pro": lambda r, i: str(r["id"]),
    "chartqa": lambda r, i: f"test-{i}",
    "docvqa": lambda r, i: str(r["questionId"]),
    "global_mmlu_tr": lambda r, i: str(r["sample_id"]),
    "mmlu": lambda r, i: f"test-{i}",
    "mmmu_val": lambda r, i: str(r["id"]),
}


# ---------------------------------------------------------------------------------------------------------------
# BFCL v3 (single-turn AST categories)
# ---------------------------------------------------------------------------------------------------------------
# BFCL writes Python-ish types; OpenAI tool schemas want JSON Schema. Same mapping as BFCL's own OpenAI handler.
_BFCL_TYPE = {"dict": "object", "float": "number", "tuple": "array", "any": "string"}


def bfcl_schema(schema: Any) -> Any:
    if isinstance(schema, dict):
        out = {}
        for k, v in schema.items():
            if k == "type" and isinstance(v, str):
                out[k] = _BFCL_TYPE.get(v, v)
            else:
                out[k] = bfcl_schema(v)
        return out
    if isinstance(schema, list):
        return [bfcl_schema(v) for v in schema]
    return schema


def tool_name(name: str) -> str:
    """Glimmer's template splits a tool name on '.' into a namespace, and OpenAI names allow [a-zA-Z0-9_-]."""
    return name.replace(".", "_")


def bfcl_item(row: dict, answer: dict | None, category: str) -> Item:
    turns = row["question"]
    messages = [dict(m) for m in turns[0]]
    tools, name_map = [], {}
    for fn in row["function"]:
        safe = tool_name(fn["name"])
        name_map[safe] = fn["name"]
        tools.append({"type": "function", "function": {
            "name": safe, "description": fn.get("description", ""), "parameters": bfcl_schema(fn["parameters"])}})
    gold = {
        "category": category,
        "relevant": "irrelevance" not in category,
        "ground_truth": answer["ground_truth"] if answer else None,
        "name_map": name_map,
        "schemas": {tool_name(fn["name"]): fn["parameters"] for fn in row["function"]},
    }
    return Item("bfcl", row["id"], messages, gold=gold, tools=tools, meta={"category": category})


def load_bfcl(bench: Bench, tier: str, hub_download: Callable[..., str] | None = None) -> list[Item]:
    if hub_download is None:
        from huggingface_hub import hf_hub_download as hub_download
    items: list[Item] = []
    for cat, (n_quick, n_full) in bench.extra["categories"].items():
        n = n_quick if tier == "quick" else n_full
        fname = f"BFCL_v3_{cat}.json"
        q_path = hub_download(bench.hf_id, fname, repo_type="dataset", revision=bench.revision)
        rows = _jsonl(q_path)
        answers = {}
        if "irrelevance" not in cat:
            a_path = hub_download(bench.hf_id, f"possible_answer/{fname}", repo_type="dataset",
                                  revision=bench.revision)
            answers = {r["id"]: r for r in _jsonl(a_path)}
        cat_items = [bfcl_item(r, answers.get(r["id"]), cat) for r in rows]
        cat_items = [it for it in cat_items if not bfcl_unpassable(it)]
        items.extend(select_subset(cat_items, n))
    return items


def bfcl_unpassable(item: Item) -> bool:
    """A ground truth that no answer can meet under BFCL's own rules: a parameter the schema requires whose possible
    values are [] or only "" (omit). Required means it must be given; those values mean nothing given can match.
    3 of the 2,311 BFCL v3 ground-truth rows at the pinned revision (e.g. live_simple_112-68-0); left out."""
    g = item.gold
    if not g["relevant"] or not g["ground_truth"]:
        return False
    for call in g["ground_truth"]:
        (name, params), = call.items()
        required = (g["schemas"].get(tool_name(name)) or {}).get("required", [])
        if any(r in params and all(v == "" for v in params[r]) for r in required):
            return True
    return False


def _jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ---------------------------------------------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------------------------------------------
def rows_to_items(bench: Bench, rows: Iterable[dict]) -> list[Item]:
    fn = ROW_TO_ITEM[bench.name]
    items = [fn(row, i) for i, row in enumerate(rows)]
    ids = [it.id for it in items]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{bench.name}: item ids are not unique")
    return items


def _parquet_files(bench: Bench) -> list[str]:
    """The pinned parquet files of a bench (paths containing extra['parquet']), downloaded once into the HF cache."""
    from huggingface_hub import HfApi, hf_hub_download

    try:
        listing = HfApi().list_repo_files(bench.hf_id, repo_type="dataset", revision=bench.revision)
    except Exception as e:  # r3: offline (HF_HUB_OFFLINE=1) or Hub down -> the pinned snapshot already in HF_HOME
        listing = _cached_files(bench, e)
    files = sorted(f for f in listing if bench.extra["parquet"] in f and f.endswith(".parquet"))
    if not files:
        raise FileNotFoundError(f"{bench.name}: no parquet file matching {bench.extra['parquet']!r}")
    return [hf_hub_download(bench.hf_id, f, repo_type="dataset", revision=bench.revision) for f in files]


def _cached_files(bench: Bench, why: Exception) -> list[str]:
    """Repo-relative paths of the files of the pinned revision that are in the local HF cache (no network)."""
    from pathlib import Path

    from huggingface_hub import snapshot_download

    try:
        root = Path(snapshot_download(bench.hf_id, repo_type="dataset", revision=bench.revision,
                                      local_files_only=True, allow_patterns=[f"*{bench.extra['parquet']}*"]))
    except Exception as e2:
        raise RuntimeError(f"{bench.name}: Hub listing failed ({why!r}) and no cached snapshot ({e2!r})") from e2
    return [str(p.relative_to(root)) for p in root.rglob("*.parquet")]


def load_parquet_items(bench: Bench, tier: str, n: int | None = None) -> list[Item]:
    """Image benches read straight from the pinned parquet files with pyarrow: no Arrow cache copy (disk), images
    kept as their stored bytes (no re-encode), and image columns read only for the chosen rows."""
    import pyarrow.parquet as pq

    from .config import subset_size

    n = n or subset_size(bench, tier)
    tables = [pq.read_table(f) for f in _parquet_files(bench)]
    light_rows, where = [], []
    for t_i, t in enumerate(tables):
        cols = [c for c in t.column_names if not c.startswith("image")]
        for r_i, row in enumerate(t.select(cols).to_pylist()):
            if bench.extra.get("mc_only") and row.get("question_type", "multiple-choice") != "multiple-choice":
                continue
            light_rows.append(row)
            where.append((t_i, r_i))
    strat_col = bench.extra.get("stratify")
    stubs = [Item(bench.name, ID_OF[bench.name](row, i), [], None,
                  meta={"idx": i, **({strat_col: row[strat_col]} if strat_col else {})})
             for i, row in enumerate(light_rows)]
    if len({s.id for s in stubs}) != len(stubs):
        raise ValueError(f"{bench.name}: item ids are not unique")
    chosen = select_subset(stubs, n, stratum=(lambda it: it.meta[strat_col]) if strat_col else None)
    fn = ROW_TO_ITEM[bench.name]
    items = []
    for s_ in chosen:
        t_i, r_i = where[s_.meta["idx"]]
        row = tables[t_i].slice(r_i, 1).to_pylist()[0]
        items.append(fn(row, s_.meta["idx"]))
    assert [it.id for it in items] == [s_.id for s_ in chosen]
    return items


def load_items(bench: Bench, tier: str, n: int | None = None) -> list[Item]:
    from .config import subset_size

    if bench.name == "bfcl":
        return load_bfcl(bench, tier)
    if "parquet" in bench.extra:
        return load_parquet_items(bench, tier, n)
    import datasets

    ds = datasets.load_dataset(bench.hf_id, bench.config, split=bench.split, revision=bench.revision)
    # Keep images as their original file bytes: no decode, no re-encode, and the request carries the exact file.
    # Memory is then about the raw files of the subset (DocVQA's 1,000 pages: a few hundred MB, estimate).
    for col, feat in ds.features.items():
        if isinstance(feat, datasets.Image):
            ds = ds.cast_column(col, datasets.Image(decode=False))
    n = n or subset_size(bench, tier)
    strat_col = bench.extra.get("stratify")
    light_cols = [c for c in ds.column_names if not c.startswith("image")]
    light = ds.select_columns(light_cols)
    stubs = [Item(bench.name, ID_OF[bench.name](row, i), [], None,
                  meta={"idx": i, **({strat_col: row[strat_col]} if strat_col else {})})
             for i, row in enumerate(light)]
    if len({s.id for s in stubs}) != len(stubs):
        raise ValueError(f"{bench.name}: item ids are not unique")
    chosen = select_subset(stubs, n, stratum=(lambda it: it.meta[strat_col]) if strat_col else None)
    fn = ROW_TO_ITEM[bench.name]
    items = [fn(ds[s.meta["idx"]], s.meta["idx"]) for s in chosen]
    assert [it.id for it in items] == [s.id for s in chosen]
    return items
