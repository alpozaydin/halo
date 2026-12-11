"""Ask a served model to read each ECG of a dataset split and save its answers with per-statement probabilities.

Works against any OpenAI-compatible endpoint: a vLLM server for our checkpoints, OpenRouter for the base model.
Conditions: ``image`` (the row's own image) and the controls ``blank`` (a white page), ``text_only`` (no image)
and ``shuffled`` (another patient's image, same variant). Output rows are appended, so an interrupted run resumes.
Every answer names the image it was asked about; resuming refuses a file that holds another setting or another image
under the same ECG and variant (another size, layout or build of the rows), so nothing is skipped as done by mistake.

``blank`` and ``text_only`` send one shared request each (``SHARED_CONDITIONS``), so they show one answer, not a rate.
Abstention rates come from a controls file (``build_dataset --controls``) under the ``image`` condition: each control
row carries its own image (or none, for a no-image control), so every row is its own request.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import logging
import math
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from PIL import Image

from inek3.ecg.report import ABSTAIN_PREFIX, STATEMENT_LINE, STATEMENTS, parse_answer

# How an answer may open: the first statement, the heart-rate line of a measurement-first answer, or an abstention.
ANSWER_OPENINGS = ("SR:", "Heart rate:", ABSTAIN_PREFIX)

logger = logging.getLogger(__name__)

CONDITIONS = ("image", "blank", "text_only", "shuffled")
# Greedy answers to these do not depend on the row (one prompt for text_only, one white page per size for blank),
# so each distinct request is sent once and its answer copied to every row.
SHARED_CONDITIONS = ("blank", "text_only")
MAX_ATTEMPTS = 5
RETRYABLE_STATUS = (408, 429)
TOP_LOGPROBS = 20  # vLLM's default --max-logprobs; fewer can drop the yes/no alternative on a confident token
# Independent per-class probe (agent Q, research/deep/r3-ecg-quality.md "design (b)"): yes/no spellings, scored with
# vLLM 0.32's logprob_token_ids. " yes"=19690 and " no"=916 are the trained tokens; the rest are a safety net.
PROBE_YES_IDS = (19690, 8628, 15580, 17313)
PROBE_NO_IDS = (916, 1537, 3318, 3775)
local_state = threading.local()


def read_conversation(row: dict) -> list[dict]:
    """The row's conversation; ``build_dataset`` stores it as a JSON string."""
    return json.loads(row["prompt"]) if isinstance(row["prompt"], str) else row["prompt"]


def read_jsonl_tolerant(path: Path) -> list[dict]:
    """Rows of a JSONL file an interrupted run may have left with a torn last line, which is dropped."""
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                logger.warning("dropping a torn line in %s", path)
    return rows


def image_ref(row: dict) -> str | None:
    """The image path the row's user turn names, as written in the rows file; None for a row with no image."""
    parts = read_conversation(row)[0]["content"]
    return parts[0].get("image") if len(parts) > 1 else None


def resume_keys(earlier: list[dict], rows: list[dict], setting: dict, out: Path) -> set[tuple]:
    """The (ecg_id, variant, condition) keys that ``earlier`` answers in ``out`` already cover for ``rows``.

    The key names neither the setting nor the image, so one answer file must hold one of each: answers from another
    model, seed, effort or route are refused, and so are answers to another image under the same ECG and variant
    (rows of another size, layout or build carry the same variant name). Answers written before answers named their
    image are not checked for it."""
    clash = [r for r in earlier if any(k in r and r[k] != v for k, v in setting.items())]
    if clash:
        found = {k: clash[0].get(k) for k in setting}
        raise SystemExit(f"{out} holds answers from another setting ({found}); write to a new --out")
    asked = {(r["ecg_id"], r["variant"]): image_ref(r) for r in rows}
    moved = [r for r in earlier if "image" in r and asked.get((r["ecg_id"], r["variant"]), r["image"]) != r["image"]]
    if moved:
        key = (moved[0]["ecg_id"], moved[0]["variant"])
        raise SystemExit(f"{out} holds answers to other images (ECG {key[0]} {key[1]}: {moved[0]['image']}, these rows "
                         f"ask {asked[key]}); write to a new --out")
    return {(r["ecg_id"], r["variant"], r["condition"]) for r in earlier}


def build_shuffle(rows: list[dict], seed: int) -> dict[int, int]:
    """Map each row to another row of the same image variant from a different patient (seeded derangement)."""
    rng = random.Random(seed)
    by_variant: dict[str, list[int]] = {}
    for i, row in enumerate(rows):
        by_variant.setdefault(row["variant"], []).append(i)
    mapping = {}
    for variant, members in by_variant.items():
        for _ in range(100):
            order = members[:]
            rng.shuffle(order)
            if all(rows[i]["patient_id"] != rows[j]["patient_id"] for i, j in zip(members, order, strict=True)):
                mapping.update(zip(members, order, strict=True))
                break
        else:
            raise RuntimeError(f"could not pair every '{variant}' ECG with another patient's image; too few rows")
    return mapping


def _image_part(data: bytes) -> dict:
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(data).decode()}}


def _blank_jpeg(size: tuple[int, int]) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, "white").save(buffer, "JPEG", quality=92)
    return buffer.getvalue()


def resolve_image(path: str, image_root: Path | None) -> Path:
    """Where a row's image is on this machine. A relative path is read under ``image_root``. An absolute path that is
    not here (rows built on Modal name /mnt/halo/...) is read under ``image_root`` from its ``images/`` part on, so a
    copy of the build folder works anywhere."""
    p = Path(path)
    if image_root is None or (p.is_absolute() and p.exists()):
        return p
    if not p.is_absolute():
        return image_root / p
    parts = p.parts
    if "images" in parts:
        return image_root.joinpath(*parts[parts.index("images"):])
    return p


def build_messages(row: dict, condition: str, shuffled_row: dict | None, image_root: Path | None = None) -> list[dict]:
    """The chat request for ``row`` under ``condition``: the user turn of the row with its image swapped as asked. A
    control row with no image part is sent as text alone under every condition."""
    parts = read_conversation(row)[0]["content"]
    question = parts[-1]
    image = parts[0] if len(parts) > 1 else None
    if condition == "text_only" or image is None:
        return [{"role": "user", "content": question["text"]}]
    if condition == "blank":
        part = _image_part(_blank_jpeg(Image.open(resolve_image(image["image"], image_root)).size))
    else:
        source = shuffled_row if condition == "shuffled" else row
        part = _image_part(resolve_image(read_conversation(source)[0]["content"][0]["image"], image_root).read_bytes())
    return [{"role": "user", "content": [part, {"type": "text", "text": question["text"]}]}]


def resolve_statement_probs(tokens: list[dict], content: str) -> dict[str, float | None]:
    """P(yes) for each statement's final line, renormalized over the yes/no alternatives of the token holding it.

    ``None`` where the line is missing or neither yes nor no is among the alternatives.
    """
    probs: dict[str, float | None] = dict.fromkeys(STATEMENTS)
    if not content.strip():
        return probs
    text = "".join(t["token"] for t in tokens)
    answer_start = max(text.rfind(content.strip()), 0)
    ends = []
    offset = 0
    for t in tokens:
        offset += len(t["token"])
        ends.append(offset)
    last_value_pos = {}
    # Match on a slice: the answer's first line follows the channel header on the same line of the token text, and
    # the pattern's ``^`` does not match at a ``pos`` argument.
    for match in STATEMENT_LINE.finditer(text[answer_start:]):
        if match.group(1).upper() in probs:
            last_value_pos[match.group(1).upper()] = answer_start + match.start(2)
    for name, pos in last_value_pos.items():
        idx = next(i for i, end in enumerate(ends) if end > pos)
        mass = {"yes": 0.0, "no": 0.0}
        for alt in tokens[idx].get("top_logprobs") or [tokens[idx]]:
            word = alt["token"].strip().lower()
            if word in mass:
                mass[word] += math.exp(alt["logprob"])
        total = mass["yes"] + mass["no"]
        probs[name] = mass["yes"] / total if total > 0 else None
    return probs


def probe_yes_prob(choice: dict) -> float | None:
    """P(yes) from a one-token probe reply, renormalised over the yes/no spellings.

    Same rule as glimmer_serving.yes_no_prob (research/deep/r2-serving/glimmer_serving.py:375-392): read the entry's
    top_logprobs AND the sampled token itself, count each distinct token string once, skip alternatives without a
    logprob. With logprob_token_ids vLLM 0.32 puts the sampled token in column 0 and returns every listed id
    (v1/worker/gpu/sample/logprob.py::compute_topk_scores; chat_completion/serving.py:1323-1328, return_all), so both
    are normally present; the union guards a reply where they are not. None if neither yes nor no is present."""
    content = ((choice.get("logprobs") or {}).get("content")) or []
    if not content:
        return None
    entry = content[0]
    mass = {"yes": 0.0, "no": 0.0}
    seen = set()
    for alt in (entry.get("top_logprobs") or []) + [entry]:
        if alt.get("logprob") is None or alt.get("token") is None or alt["token"] in seen:
            continue
        seen.add(alt["token"])
        word = alt["token"].strip().lower()
        if word in mass:
            mass[word] += math.exp(alt["logprob"])
    total = mass["yes"] + mass["no"]
    return mass["yes"] / total if total > 0 else None


def resolve_abstain_prob(tokens: list[dict], content: str) -> float | None:
    """P(the answer opens with ``Unreadable``): the mass of the top alternatives at the answer's first token that are
    a prefix of it, two characters or more (Glimmer writes it as ``Unread`` + ``able``; a lone ``U`` does not count). 0 when none is among the top alternatives, ``None``
    when the reply carried no log-probabilities."""
    if not tokens or not content.strip():
        return None
    text = "".join(t["token"] for t in tokens)
    start = text.rfind(content.strip())
    if start < 0:
        return None
    offset = 0
    for t in tokens:
        offset += len(t["token"])
        if offset > start:
            word = ABSTAIN_PREFIX.lower()
            return sum(math.exp(alt["logprob"]) for alt in (t.get("top_logprobs") or [t])
                       if len(alt["token"].strip()) >= 2 and word.startswith(alt["token"].strip().lower()))
    return None


def _session() -> requests.Session:
    if not hasattr(local_state, "session"):
        local_state.session = requests.Session()
    return local_state.session


def _post(url: str, headers: dict, body: dict) -> dict:
    """POST with retries on network errors, 5xx, 408 and 429; any other 4xx fails at once."""
    error = ""
    for attempt in range(MAX_ATTEMPTS):
        try:
            resp = _session().post(url, headers=headers, json=body, timeout=600)
            if resp.status_code == 200:
                return resp.json()
            error = f"HTTP {resp.status_code}: {resp.text[:300]}"
            if 400 <= resp.status_code < 500 and resp.status_code not in RETRYABLE_STATUS:
                break
        except requests.RequestException as exc:
            error = str(exc)
        time.sleep(2**attempt)
    raise RuntimeError(f"request failed: {error}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows", type=Path, required=True, help="a split JSONL written by build_dataset")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--base-url", required=True, help="e.g. http://localhost:8000/v1 or https://openrouter.ai/api/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-key-env", default="", help="environment variable holding the API key, if one is needed")
    ap.add_argument("--conditions", default="image", help=f"comma list of {CONDITIONS}")
    ap.add_argument("--variant", default="", help="only rows of this image variant (default: all)")
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--openrouter", action="store_true", help="send the effort as OpenRouter's reasoning field")
    ap.add_argument("--max-tokens", type=int, default=1536, help="covers any reasoning before the ~60-token read")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0,
                    help="sent in every request body and written on every answer; also draws the shuffled images")
    ap.add_argument("--image-root", type=Path,
                    help="folder that relative image paths (and the images/ part of absent absolute ones) are read "
                    "under; default: the folder of --rows")
    ap.add_argument("--answer-route", default="", choices=("", "user"),
                    help="'user' asks the template to open the answer channel (to=user) itself: no reasoning turn")
    ap.add_argument("--temperature", type=float, default=0.0,
                    help="sampling temperature of generation requests (default 0, greedy, as every eval uses)")
    ap.add_argument("--repetition-penalty", type=float, default=0.0,
                    help="vLLM repetition_penalty for generation requests; 0 sends none (the default)")
    ap.add_argument("--system-file", type=Path,
                    help="send this file's text as a system turn before the user turn (default: no system turn, "
                         "as every eval uses)")
    ap.add_argument("--probe", action="store_true",
                    help="instead of generating, score P(yes) for each statement with an independent one-token "
                         "probe: assistant prefill '<NAME>:' (no trailing space), continue_final_message")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    system_text = args.system_file.read_text().strip() if args.system_file else ""
    conditions = args.conditions.split(",")
    if set(conditions) - set(CONDITIONS):
        ap.error(f"unknown conditions {sorted(set(conditions) - set(CONDITIONS))}")

    image_root = (args.image_root or args.rows.parent).resolve()
    rows = [r for r in read_jsonl_tolerant(args.rows) if not args.variant or r["variant"] == args.variant]
    rows = rows[: args.limit or None]
    shuffle = build_shuffle(rows, args.seed) if "shuffled" in conditions else {}
    done = set()
    if args.out.exists():
        setting = {"model": args.model, "seed": args.seed, "reasoning_effort": args.reasoning_effort,
                   "mode": "probe" if args.probe else ("route-" + args.answer_route if args.answer_route else "free")}
        done = resume_keys(read_jsonl_tolerant(args.out), rows, setting, args.out)
    todo = [(i, c) for c in conditions for i, r in enumerate(rows) if (r["ecg_id"], r["variant"], c) not in done]
    logger.info(f"{len(todo)} rows to answer ({len(done)} already done)")

    headers = {"Content-Type": "application/json"}
    if args.api_key_env:
        headers["Authorization"] = f"Bearer {os.environ[args.api_key_env]}"
    url = args.base_url.rstrip("/") + "/chat/completions"
    write_lock = threading.Lock()
    shared_answers: dict[str, dict] = {}
    shared_locks: dict[str, threading.Lock] = {}
    args.out.parent.mkdir(parents=True, exist_ok=True)

    def ask(messages: list[dict]) -> dict:
        body = {
            "model": args.model,
            "messages": messages,
            "temperature": args.temperature,
            "max_tokens": args.max_tokens,
            "logprobs": True,
            "top_logprobs": TOP_LOGPROBS,
            "seed": args.seed,  # changes nothing at temperature 0 but serving nondeterminism; makes the seed visible
        }
        if args.repetition_penalty:
            body["repetition_penalty"] = args.repetition_penalty
        if args.openrouter:
            body["reasoning"] = {"effort": args.reasoning_effort}
        else:
            body["chat_template_kwargs"] = {"reasoning_effort": args.reasoning_effort}
            if args.answer_route:
                body["chat_template_kwargs"]["answer_route"] = args.answer_route
        return _post(url, headers, body)

    def probe(messages: list[dict]) -> dict:
        """Nine one-token requests, one per statement; the image prefix is shared, so prefix caching applies."""
        probs = {}
        for name in STATEMENTS:
            body = {
                "model": args.model,
                "messages": [*messages, {"role": "assistant", "content": f"{name}:"}],
                "add_generation_prompt": False,
                "continue_final_message": True,
                "temperature": 0,
                "max_tokens": 1,
                "logprobs": True,
                # vLLM 0.32 ignores top_logprobs when logprob_token_ids is set (protocol.py:760-766 passes
                # logprobs=None to sampling) and returns all listed ids; 20 only matters on a server without the ids
                # feature, where it still yields the top-20 alternatives.
                "top_logprobs": TOP_LOGPROBS,
                "logprob_token_ids": [*PROBE_YES_IDS, *PROBE_NO_IDS],
                "seed": args.seed,
                "chat_template_kwargs": {"reasoning_effort": args.reasoning_effort},
            }
            probs[name] = probe_yes_prob(_post(url, headers, body)["choices"][0])
        return probs

    def run(item: tuple[int, str]) -> None:
        i, condition = item
        row = rows[i]
        messages = build_messages(row, condition, rows[shuffle[i]] if shuffle else None, image_root)
        if system_text:
            messages = [{"role": "system", "content": system_text}, *messages]
        if args.probe:
            probs = probe(messages)
            out = {"ecg_id": row["ecg_id"], "variant": row["variant"], "condition": condition, "model": args.model,
                   "image": image_ref(row), "mode": "probe", "seed": args.seed,
                   "reasoning_effort": args.reasoning_effort,
                   "content": "", "reasoning": None, "finish_reason": None,
                   "statement_probs": probs, "statements": {n: (None if p is None else p >= 0.5)
                                                            for n, p in probs.items()},
                   "heart_rate": None, "boxed": None, "usage": None}
            with write_lock, open(args.out, "a") as f:
                f.write(json.dumps(out) + "\n")
            return
        if condition in SHARED_CONDITIONS:
            key = hashlib.sha256(json.dumps(messages).encode()).hexdigest()
            with write_lock:
                lock = shared_locks.setdefault(key, threading.Lock())
            with lock:
                if key not in shared_answers:
                    shared_answers[key] = ask(messages)
            reply = shared_answers[key]
        else:
            reply = ask(messages)
        choice = reply["choices"][0]
        content = choice["message"].get("content") or ""
        if args.answer_route and condition == "image":
            # The forced channel must leave no reasoning turn. A reasoning turn here means the server's template does
            # not know answer_route (e.g. an image without the patched template): stop instead of silently scoring
            # free generation under the forced-route label.
            if choice["message"].get("reasoning_content") or choice["message"].get("reasoning"):
                raise RuntimeError(f"--answer-route {args.answer_route} produced a reasoning turn on ECG {row['ecg_id']};"
                                   " is the patched chat template loaded?")
            if not content.lstrip().startswith(ANSWER_OPENINGS):
                logger.warning("forced-route answer for ECG %s does not open with one of %s: %r", row["ecg_id"],
                               ANSWER_OPENINGS, content[:60])
        tokens = (choice.get("logprobs") or {}).get("content") or []
        parsed = parse_answer(content)
        out = {
            "ecg_id": row["ecg_id"],
            "variant": row["variant"],
            "condition": condition,
            "model": args.model,
            "image": image_ref(row),
            "content": content,
            "reasoning": choice["message"].get("reasoning_content") or choice["message"].get("reasoning"),
            "finish_reason": choice.get("finish_reason"),
            "statement_probs": resolve_statement_probs(tokens, content),
            "statements": parsed.statements,
            "heart_rate": parsed.heart_rate,
            "boxed": None if parsed.boxed is None else sorted(parsed.boxed),
            "abstained": parsed.abstained,
            "p_abstain_first_token": resolve_abstain_prob(tokens, content),
            "usage": reply.get("usage"),
            "mode": "route-" + args.answer_route if args.answer_route else "free",
            "reasoning_effort": args.reasoning_effort,
            "seed": args.seed,
        }
        if condition == "shuffled":
            out["image_from_ecg_id"] = rows[shuffle[i]]["ecg_id"]
        with write_lock, open(args.out, "a") as f:
            f.write(json.dumps(out) + "\n")

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for n, _ in enumerate(pool.map(run, todo), start=1):
            if n % 100 == 0 or n == len(todo):
                logger.info(f"  {n}/{len(todo)}")


if __name__ == "__main__":
    main()
