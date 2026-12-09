"""Ask a closed frontier model to read each ECG of a split, and save its answers in ``predict.py``'s format so that
``evaluate.py`` scores them with the same parser and metrics as our own checkpoints.

The model gets the row's own image and the same question our model gets, plus one extra instruction: a last line
``Confidence: {...}`` with its 0-100 confidence that each statement is true. The confidences become
``statement_probs`` (for AUROC); the decisions, heart rate and box are parsed from the answer as usual. The extra line
is removed from ``content`` and kept in ``raw_content``.

Requests go to an OpenAI-compatible chat endpoint: OpenRouter by default (one key for Anthropic, OpenAI and Google
models), or a provider's own endpoint with ``--base-url``/``--api-key-env``/``--effort-field``. Nothing here may feed
training or checkpoint selection: the providers' terms forbid using outputs to build competing models.

Output rows are appended, so an interrupted run resumes. ``--max-cost`` stops new requests once the recorded spend
reaches the limit (OpenRouter reports the cost of each request; elsewhere it is computed from ``--price-in/out``).
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from inek3.ecg.predict import _post, build_messages, read_jsonl_tolerant
from inek3.ecg.report import STATEMENTS

logger = logging.getLogger(__name__)

CONFIDENCE_INSTRUCTION = (
    "\nAfter the \\boxed{...} line, add one last line that starts with 'Confidence:' followed by a JSON object that "
    "gives, for each of the nine statements, your confidence from 0 to 100 that the statement is true, for example "
    'Confidence: {"SR": 95, "AFIB": 2, "STACH": 1, "SBRAD": 3, "NORM": 80, "MI": 5, "STTC": 10, "CD": 4, "HYP": 6}'
)
_CONFIDENCE_LINE = re.compile(r"^\W*confidence\W*:?\s*(\{.*?\})", re.IGNORECASE | re.MULTILINE)


def select_rows(rows: list[dict], variant: str, limit: int, seed: int) -> list[dict]:
    """Rows of ``variant``; with ``limit``, a seeded random sample of that many, kept in file order."""
    rows = [r for r in rows if not variant or r["variant"] == variant]
    if limit and limit < len(rows):
        keep = set(random.Random(seed).sample(range(len(rows)), limit))
        rows = [r for i, r in enumerate(rows) if i in keep]
    return rows


def remap_image(row: dict, old: str, new: str) -> dict:
    """The row with its image path moved from ``old`` (the Modal volume path) to ``new`` (a local copy)."""
    if not old:
        return row
    conversation = json.loads(row["prompt"]) if isinstance(row["prompt"], str) else row["prompt"]
    for part in conversation[0]["content"]:
        if part.get("type") == "image" and part["image"].startswith(old):
            part["image"] = new + part["image"][len(old):]
    return {**row, "prompt": json.dumps(conversation)}


def split_confidence(text: str) -> tuple[str, dict[str, float | None]]:
    """The answer without its confidence line, and P(true) per statement from that line (None where missing)."""
    probs: dict[str, float | None] = dict.fromkeys(STATEMENTS)
    match = None
    for match in _CONFIDENCE_LINE.finditer(text):
        pass
    if match is None:
        return text, probs
    try:
        values = json.loads(match.group(1))
    except json.JSONDecodeError:
        return text, probs
    for name in STATEMENTS:
        value = values.get(name) if isinstance(values, dict) else None
        if isinstance(value, (int, float)) and 0 <= value <= 100:
            probs[name] = float(value) / 100
    start, end = match.span()
    line_end = text.find("\n", end)
    return (text[:start] + ("" if line_end < 0 else text[line_end + 1:])).rstrip(), probs


def effort_body(field: str, effort: str) -> dict:
    """The request fields that set the reasoning effort for each kind of endpoint."""
    if field == "openrouter":
        return {"reasoning": {"effort": effort}}
    if field == "openai":
        return {"reasoning_effort": effort}
    return {}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", type=Path, required=True, help="a split JSONL written by build_dataset")
    ap.add_argument("--out", type=Path, required=True, help="predictions JSONL (appended to; resumes)")
    ap.add_argument("--rows-out", type=Path, help="write the selected rows here, to pass to evaluate.py --rows")
    ap.add_argument("--model", required=True, help="e.g. anthropic/claude-opus-5.5 on OpenRouter")
    ap.add_argument("--base-url", default="https://openrouter.ai/api/v1")
    ap.add_argument("--api-key-env", default="OPENROUTER_API_KEY")
    ap.add_argument("--effort", default="low", help="reasoning effort; 'none' sends no effort field")
    ap.add_argument("--effort-field", choices=("openrouter", "openai", "none"), default="openrouter")
    ap.add_argument("--variant", default="clean")
    ap.add_argument("--limit", type=int, default=0, help="seeded random sample of this many rows (0: all)")
    ap.add_argument("--sample-seed", type=int, default=0)
    ap.add_argument("--image-from", default="/mnt/halo/ecg", help="image path prefix in the rows")
    ap.add_argument("--image-to", default="", help="local folder that replaces --image-from")
    ap.add_argument("--max-tokens", type=int, default=16000, help="room for reasoning plus the ~80-token read")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-cost", type=float, required=True, help="stop sending once this many dollars are spent")
    ap.add_argument("--price-in", type=float, default=0.0, help="$/M input tokens, if the endpoint reports no cost")
    ap.add_argument("--price-out", type=float, default=0.0, help="$/M output tokens, if the endpoint reports no cost")
    ap.add_argument("--no-confidence", action="store_true", help="send the question exactly as our model gets it")
    ap.add_argument("--provider", default="",
                    help="OpenRouter provider slug to pin (e.g. anthropic, openai, google-ai-studio): no fallbacks, "
                         "and every sent parameter must be supported, so all rows see the same serving stack")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    rows = select_rows(read_jsonl_tolerant(args.rows), args.variant, args.limit, args.sample_seed)
    rows = [remap_image(r, args.image_from, args.image_to) for r in rows]
    if args.rows_out:
        args.rows_out.parent.mkdir(parents=True, exist_ok=True)
        args.rows_out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    done = set()
    spent = 0.0
    if args.out.exists():
        for r in read_jsonl_tolerant(args.out):
            if r.get("model") == args.model and r.get("effort") == args.effort:
                if not r.get("error"):  # a failed request is asked again; evaluate.py keeps the last row per ECG
                    done.add((r["ecg_id"], r["variant"]))
                spent += r.get("cost_usd") or 0.0
    todo = [r for r in rows if (r["ecg_id"], r["variant"]) not in done]
    logger.info(f"{args.model} at effort {args.effort}: {len(todo)} rows to answer, {len(done)} done, ${spent:.2f} spent")

    url = args.base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {os.environ[args.api_key_env]}"}
    lock = threading.Lock()
    state = {"spent": spent, "stopped": False}
    args.out.parent.mkdir(parents=True, exist_ok=True)

    def run(row: dict) -> None:
        with lock:
            if state["spent"] >= args.max_cost:
                state["stopped"] = True
                return
        messages = build_messages(row, "image", None)
        if not args.no_confidence:
            messages[0]["content"][-1]["text"] += CONFIDENCE_INSTRUCTION
        # OpenAI's own endpoint refuses max_tokens on reasoning models; it takes max_completion_tokens.
        budget_field = "max_completion_tokens" if args.effort_field == "openai" else "max_tokens"
        body = {"model": args.model, "messages": messages, budget_field: args.max_tokens}
        if args.effort != "none":
            body.update(effort_body(args.effort_field, args.effort))
        if args.effort_field == "openrouter":
            body["usage"] = {"include": True}
        if args.provider:
            body["provider"] = {"only": [args.provider], "allow_fallbacks": False, "require_parameters": True}
        started = time.time()
        error = None
        try:
            resp = _post(url, headers, body)
        except RuntimeError as exc:  # a refusal at the API level or a persistent error: record it, count it wrong
            resp, error = {}, str(exc)[:500]
        choice = (resp.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        raw = message.get("content") or ""
        content, probs = split_confidence(raw)
        usage = resp.get("usage") or {}
        cost = usage.get("cost")
        if cost is None:
            cost = (usage.get("prompt_tokens", 0) * args.price_in + usage.get("completion_tokens", 0) * args.price_out) / 1e6
        record = {
            "ecg_id": row["ecg_id"], "variant": row["variant"], "condition": "image", "model": args.model,
            "effort": args.effort, "content": content, "raw_content": raw,
            "reasoning": message.get("reasoning"), "finish_reason": choice.get("finish_reason"),
            "statement_probs": probs, "usage": usage, "cost_usd": cost, "seconds": round(time.time() - started, 1),
            "provider": resp.get("provider"), "error": error,
        }
        with lock:
            state["spent"] += cost
            with args.out.open("a") as f:
                f.write(json.dumps(record) + "\n")

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(run, todo))
    logger.info(f"done: ${state['spent']:.2f} spent" + ("; stopped at --max-cost" if state["stopped"] else ""))


if __name__ == "__main__":
    main()
