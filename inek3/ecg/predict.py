"""Ask a served model to read each ECG of a dataset split and save its answers with per-statement probabilities.

Works against any OpenAI-compatible endpoint: a vLLM server for our checkpoints, OpenRouter for the base model.
Conditions: ``image`` (the row's own image) and the controls ``blank`` (a white page), ``text_only`` (no image)
and ``shuffled`` (another patient's image). Output rows are appended, so an interrupted run resumes.
"""

from __future__ import annotations

import argparse
import base64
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

from inek3.ecg.report import STATEMENTS, parse_answer

logger = logging.getLogger(__name__)

CONDITIONS = ("image", "blank", "text_only", "shuffled")
MAX_ATTEMPTS = 5
TOP_LOGPROBS = 5


def read_conversation(row: dict) -> list[dict]:
    """The row's conversation; ``build_dataset`` stores it as a JSON string."""
    return json.loads(row["prompt"]) if isinstance(row["prompt"], str) else row["prompt"]


def build_shuffle(rows: list[dict], seed: int) -> dict[int, int]:
    """Map each row index to another row's index from a different patient, as a seeded random derangement."""
    rng = random.Random(seed)
    order = list(range(len(rows)))
    for _ in range(100):
        rng.shuffle(order)
        if all(rows[i]["patient_id"] != rows[j]["patient_id"] for i, j in enumerate(order)):
            return dict(enumerate(order))
    raise RuntimeError("could not pair every ECG with another patient's image; the split is too small")


def _image_part(path: str | None, size: tuple[int, int] | None) -> dict:
    if path is None:
        buffer = io.BytesIO()
        Image.new("RGB", size, "white").save(buffer, "JPEG", quality=92)
        data = buffer.getvalue()
    else:
        data = Path(path).read_bytes()
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(data).decode()}}


def build_messages(row: dict, condition: str, shuffled_row: dict | None) -> list[dict]:
    """The chat request for ``row`` under ``condition``: the user turn of the row with its image swapped as asked."""
    image, question = read_conversation(row)[0]["content"]
    if condition == "text_only":
        return [{"role": "user", "content": question["text"]}]
    if condition == "blank":
        size = Image.open(image["image"]).size
        part = _image_part(None, size)
    else:
        source = shuffled_row if condition == "shuffled" else row
        part = _image_part(read_conversation(source)[0]["content"][0]["image"], None)
    return [{"role": "user", "content": [part, {"type": "text", "text": question["text"]}]}]


def resolve_statement_probs(tokens: list[dict], content: str) -> dict[str, float | None]:
    """P(yes) for each statement line of the answer, renormalized over the yes/no alternatives at that token.

    ``None`` where the line is missing or neither yes nor no is among the top alternatives.
    """
    text = "".join(t["token"] for t in tokens)
    answer_start = max(text.rfind(content.strip()), 0) if content.strip() else 0
    probs: dict[str, float | None] = dict.fromkeys(STATEMENTS)
    offset = 0
    starts = []
    for t in tokens:
        starts.append(offset)
        offset += len(t["token"])
    for name in STATEMENTS:
        anchor = text.rfind(f"{name}:", answer_start)  # the final read, as parse_answer takes it
        if anchor < 0:
            continue
        after = anchor + len(name) + 1
        idx = next((i for i, s in enumerate(starts) if s + len(tokens[i]["token"]) > after and tokens[i]["token"].strip()), None)
        if idx is None:
            continue
        mass = {"yes": 0.0, "no": 0.0}
        for alt in tokens[idx].get("top_logprobs") or [tokens[idx]]:
            word = alt["token"].strip().lower()
            if word in mass:
                mass[word] += math.exp(alt["logprob"])
        total = mass["yes"] + mass["no"]
        probs[name] = mass["yes"] / total if total > 0 else None
    return probs


def _post(session: requests.Session, url: str, headers: dict, body: dict) -> dict:
    for attempt in range(MAX_ATTEMPTS):
        try:
            resp = session.post(url, headers=headers, json=body, timeout=300)
            if resp.status_code == 200:
                return resp.json()
            error = f"HTTP {resp.status_code}: {resp.text[:200]}"
        except requests.RequestException as exc:
            error = str(exc)
        time.sleep(2**attempt)
    raise RuntimeError(f"request failed {MAX_ATTEMPTS} times: {error}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows", type=Path, required=True, help="a split JSONL written by build_dataset")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--base-url", required=True, help="e.g. http://localhost:8000/v1 or https://openrouter.ai/api/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-key-env", default="", help="environment variable holding the API key, if one is needed")
    ap.add_argument("--conditions", default="image", help=f"comma list of {CONDITIONS}")
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--openrouter", action="store_true", help="send the effort as OpenRouter's reasoning field")
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    conditions = args.conditions.split(",")
    if set(conditions) - set(CONDITIONS):
        ap.error(f"unknown conditions {sorted(set(conditions) - set(CONDITIONS))}")

    rows = [json.loads(line) for line in args.rows.read_text().splitlines() if line.strip()]
    rows = rows[: args.limit or None]
    shuffle = build_shuffle(rows, args.seed) if "shuffled" in conditions else {}
    done = set()
    if args.out.exists():
        done = {(r["ecg_id"], r["variant"], r["condition"]) for r in map(json.loads, args.out.read_text().splitlines())}
    todo = [(i, c) for c in conditions for i, r in enumerate(rows) if (r["ecg_id"], r["variant"], c) not in done]
    logger.info(f"{len(todo)} requests to send ({len(done)} already done)")

    headers = {"Content-Type": "application/json"}
    if args.api_key_env:
        headers["Authorization"] = f"Bearer {os.environ[args.api_key_env]}"
    url = args.base_url.rstrip("/") + "/chat/completions"
    lock = threading.Lock()
    session = requests.Session()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    def run(item: tuple[int, str]) -> None:
        i, condition = item
        row = rows[i]
        body = {
            "model": args.model,
            "messages": build_messages(row, condition, rows[shuffle[i]] if shuffle else None),
            "temperature": 0,
            "max_tokens": args.max_tokens,
            "logprobs": True,
            "top_logprobs": TOP_LOGPROBS,
        }
        if args.openrouter:
            body["reasoning"] = {"effort": args.reasoning_effort}
        else:
            body["chat_template_kwargs"] = {"reasoning_effort": args.reasoning_effort}
        reply = _post(session, url, headers, body)
        choice = reply["choices"][0]
        content = choice["message"].get("content") or ""
        tokens = (choice.get("logprobs") or {}).get("content") or []
        parsed = parse_answer(content)
        out = {
            "ecg_id": row["ecg_id"],
            "variant": row["variant"],
            "condition": condition,
            "model": args.model,
            "content": content,
            "statement_probs": resolve_statement_probs(tokens, content) if tokens else dict.fromkeys(STATEMENTS),
            "statements": parsed.statements,
            "heart_rate": parsed.heart_rate,
            "boxed": None if parsed.boxed is None else sorted(parsed.boxed),
            "usage": reply.get("usage"),
        }
        if condition == "shuffled":
            out["image_from_ecg_id"] = rows[shuffle[i]]["ecg_id"]
        with lock, open(args.out, "a") as f:
            f.write(json.dumps(out) + "\n")

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for n, _ in enumerate(pool.map(run, todo), start=1):
            if n % 50 == 0 or n == len(todo):
                logger.info(f"  {n}/{len(todo)}")


if __name__ == "__main__":
    main()
