"""Ask a closed frontier model to read each ECG of a split, and save its answers in ``predict.py``'s format so that
``evaluate.py`` and ``frontier_compare.py`` score them with the same parser and metrics as our own checkpoints.

The model gets the row's own image and the same question our model gets, plus one extra instruction: a last line
``Confidence: {...}`` with its 0-100 confidence that each statement is true. The confidences become
``statement_probs`` (for AUROC); the decisions, heart rate and box are parsed from the answer as usual. The extra line
is removed from ``content`` and kept in ``raw_content``.

Images are found as predict finds them (``predict.resolve_image``): a row that names a Volume path (/mnt/halo/...)
is read under ``--image-root`` from its ``images/`` part on, so the frontier model gets the same JPEG bytes our model
reads. Every answer names its image and the SHA-256 of the bytes sent. The older ``--image-from``/``--image-to``
prefix swap still works; it cannot be combined with ``--image-root``.

Rows: those of ``--variant``, then those of ``--part`` as ``run_eval.select_rows`` itself picks them (``--part
frozen`` asks exactly the rows ``run_eval --part frozen`` scores), then with ``--limit`` a seeded sample of those.

Prompt arms (pre-registration section 4). ``--prompt-arm`` is written on every answer; ``frontier_compare`` reads an
arm that starts with P2 as one that was given the definitions. P1 is the row's question plus the confidence line. P2
is P1 with the text of ``--extra-instruction-file`` (``frontier-p2-definitions.txt``) between the question and the
confidence line. P2-high is P2 at effort high. The runner refuses a label that would misdescribe the request: a P2 arm
needs the pre-registered definitions (their SHA-256 is checked) while P1 takes no extra file. Only P2-high runs at
effort high.

Every answer records the model asked for and the model that answered (``model_served``), the endpoint, the provider
(``provider_pin`` as asked; ``provider`` as the reply names it, which a provider's own endpoint leaves empty), the
effort, the token budget, the arm, the extra file's SHA-256, the row selection and the UTC date of the request:
a provider can change a model behind the same name.

Requests go to an OpenAI-compatible chat endpoint: OpenRouter by default (one key for Anthropic, OpenAI and Google
models), or a provider's own endpoint with ``--base-url``/``--api-key-env``/``--effort-field``. The key is read from
the environment variable that ``--api-key-env`` names; no key goes on a command line or in a file here. Nothing here
may feed training or checkpoint selection: the providers' terms forbid using outputs to build competing models.

Output rows are appended, so an interrupted run resumes; a failed request is asked again. One ``--out`` holds one
setting (the fields above): a resume into a file that holds another setting or other images is refused, as predict
refuses one. ``--max-cost`` stops new requests once the recorded spend reaches the limit. OpenRouter reports the cost
of each request; elsewhere it is computed from ``--price-in/out``, which are then required. ``--shared-budget`` adds
the spend recorded in other answer files paid from the same cap. Requests in flight when the cap is reached still
finish, so a run can pass the cap by up to ``--workers`` requests.

Pre-registered runs (inek3-halo notes/2026-12-10-egemertbalcik-frontier-preregistration.md, sections 3, 4, 7 and
10). G1 is a copy of the Volume folder /mnt/halo/ecg/g1 (val-la-meas.jsonl with its images/ folder). EVAL is the
folder of the fold-10 rows file that run_eval reads (EVAL/test.jsonl here) with its images/ folder. Run the three
fold-9 runs one after another: each counts the other two files' spend toward the one $20.5 cap.

    # Fold 9, GPT-6.2 Astra on OpenAI's API (Alp's trial credit; $8/$40 per M tokens as in the fold-9 card).
    # P1 at low effort on a seeded 120 of the 500 clean gate records; --rows-out keeps the 120 for P2-high.
    python -m inek3.ecg.frontier --rows G1/val-la-meas.jsonl --image-root G1 --variant clean --part all \\
        --limit 120 --sample-seed 1 --rows-out f9/rows-120.jsonl \\
        --model gpt-6.2-astra --base-url https://api.openai.com/v1 --api-key-env OPENAI_API_KEY \\
        --effort-field openai --effort low --max-tokens 4000 --price-in 8 --price-out 40 \\
        --prompt-arm P1 --out f9/preds-astra-p1.jsonl \\
        --max-cost 20.5 --shared-budget f9/preds-astra-p2.jsonl --shared-budget f9/preds-astra-p2-high.jsonl
    # P2 at low effort on the same 120.
    python -m inek3.ecg.frontier --rows G1/val-la-meas.jsonl --image-root G1 --variant clean --part all \\
        --limit 120 --sample-seed 1 \\
        --model gpt-6.2-astra --base-url https://api.openai.com/v1 --api-key-env OPENAI_API_KEY \\
        --effort-field openai --effort low --max-tokens 4000 --price-in 8 --price-out 40 \\
        --prompt-arm P2 --extra-instruction-file inek3/ecg/frontier-p2-definitions.txt --out f9/preds-astra-p2.jsonl \\
        --max-cost 20.5 --shared-budget f9/preds-astra-p1.jsonl --shared-budget f9/preds-astra-p2-high.jsonl
    # P2-high: 60 of those 120 at effort high.
    python -m inek3.ecg.frontier --rows f9/rows-120.jsonl --image-root G1 --variant clean --part all \\
        --limit 60 --sample-seed 2 --rows-out f9/rows-60.jsonl \\
        --model gpt-6.2-astra --base-url https://api.openai.com/v1 --api-key-env OPENAI_API_KEY \\
        --effort-field openai --effort high --max-tokens 16000 --price-in 8 --price-out 40 \\
        --prompt-arm P2-high --extra-instruction-file inek3/ecg/frontier-p2-definitions.txt \\
        --out f9/preds-astra-p2-high.jsonl \\
        --max-cost 20.5 --shared-budget f9/preds-astra-p1.jsonl --shared-budget f9/preds-astra-p2.jsonl

    # Fold 10 uses the arm section 7 chose on fold 9: ARM is P1 or P2. For P2 add
    #     --extra-instruction-file inek3/ecg/frontier-p2-definitions.txt
    # Astra on all 1,000 frozen records.
    python -m inek3.ecg.frontier --rows EVAL/test.jsonl --image-root EVAL --variant clean --part frozen \\
        --model gpt-6.2-astra --base-url https://api.openai.com/v1 --api-key-env OPENAI_API_KEY \\
        --effort-field openai --effort low --max-tokens 4000 --price-in 8 --price-out 40 \\
        --prompt-arm ARM --out f10/preds-astra.jsonl --max-cost 44
    # Gemini 4 Carbon on OpenRouter on a seeded 250 of the 1,000: provider pinned, no fallbacks.
    python -m inek3.ecg.frontier --rows EVAL/test.jsonl --image-root EVAL --variant clean --part frozen \\
        --limit 250 --sample-seed 0 --rows-out f10/rows-carbon-250.jsonl \\
        --model google/gemini-4-carbon --provider google-ai-studio --api-key-env OPENROUTER_API_KEY \\
        --base-url https://openrouter.ai/api/v1 --effort-field openrouter --effort low --max-tokens 4000 \\
        --prompt-arm ARM --out f10/preds-carbon.jsonl --max-cost 2.1
    # Muse Spark Open on Nebius Token Factory on all 1,000, once a key exists. SPARK_ID, NEBIUS_URL and the two
    # prices come from the Nebius console; whether it takes reasoning_effort is unverified (else --effort-field
    # none --effort none).
    python -m inek3.ecg.frontier --rows EVAL/test.jsonl --image-root EVAL --variant clean --part frozen \\
        --model SPARK_ID --base-url NEBIUS_URL --api-key-env NEBIUS_API_KEY \\
        --effort-field openai --effort low --max-tokens 4000 --price-in PRICE_IN --price-out PRICE_OUT \\
        --prompt-arm ARM --out f10/preds-spark.jsonl --max-cost 25

    # Fold-10 score (section 10), on run_eval's rows of the same records:
    python -m inek3.ecg.frontier_compare --rows runs/ecg/rows.jsonl --ours ours=runs/ecg/seed0/preds.jsonl \\
        --arm astra=f10/preds-astra.jsonl --arm carbon=f10/preds-carbon.jsonl --arm spark=f10/preds-spark.jsonl \\
        --primary astra --out f10/frontier.json
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import logging
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from inek3.ecg import run_eval
from inek3.ecg.predict import _post, build_messages, image_ref, read_jsonl_tolerant, resolve_image, resume_keys
from inek3.ecg.report import STATEMENTS

logger = logging.getLogger(__name__)

CONFIDENCE_INSTRUCTION = (
    "\nAfter the \\boxed{...} line, add one last line that starts with 'Confidence:' followed by a JSON object that "
    "gives, for each of the nine statements, your confidence from 0 to 100 that the statement is true, for example "
    'Confidence: {"SR": 95, "AFIB": 2, "STACH": 1, "SBRAD": 3, "NORM": 80, "MI": 5, "STTC": 10, "CD": 4, "HYP": 6}'
)
_CONFIDENCE_LINE = re.compile(r"^\W*confidence\W*:?\s*(\{.*?\})", re.IGNORECASE | re.MULTILINE)
PROMPT_ARMS = ("P1", "P2", "P2-high")
DEFINITIONS_FILE = Path(__file__).resolve().parent / "frontier-p2-definitions.txt"
# Pre-registration section 4: the SHA-256 of the P2 definitions file. It covers the file's bytes as committed, which
# open with an empty line and end without a newline.
DEFINITIONS_SHA256 = "9afb5fb73bd543a44ddea96c454744ea266be1eb6dfeea94e626dbc23698fab1"


def select_rows(rows: list[dict], variant: str, limit: int, seed: int, part: str = "all",
                split_file: Path = run_eval.SPLIT_FILE) -> list[dict]:
    """Rows of ``variant``; then the rows of ``part`` as ``run_eval.select_rows`` picks them ('all' keeps every row);
    with ``limit``, a seeded random sample of that many, kept in file order."""
    rows = [r for r in rows if not variant or r["variant"] == variant]
    rows = run_eval.select_rows(rows, part, split_file)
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


def read_instruction(path: Path | None) -> tuple[str, str | None]:
    """The text of an extra instruction file and the SHA-256 of its bytes ('' and None without a file). The bytes are
    decoded as they are, with no newline added or translated, so the hash names exactly the text that is sent."""
    if path is None:
        return "", None
    data = path.read_bytes()
    return data.decode("utf-8"), hashlib.sha256(data).hexdigest()


def check_arm(arm: str, effort: str, extra_sha256: str | None) -> None:
    """Refuse a ``--prompt-arm`` label that would misdescribe the request (pre-registration section 4)."""
    if arm.startswith("P2"):
        if extra_sha256 is None:
            raise SystemExit(f"--prompt-arm {arm} needs --extra-instruction-file {DEFINITIONS_FILE.name}")
        if extra_sha256 != DEFINITIONS_SHA256:
            raise SystemExit(f"--prompt-arm {arm}: the extra instruction file has SHA-256 {extra_sha256}, not the "
                             f"pre-registered {DEFINITIONS_SHA256} of {DEFINITIONS_FILE.name}")
    elif extra_sha256 is not None:
        raise SystemExit(f"--prompt-arm {arm} sends the row's question with the confidence line alone; "
                         "drop --extra-instruction-file or name a P2 arm")
    if arm.endswith("-high") and effort != "high":
        raise SystemExit(f"--prompt-arm {arm} is the high-effort arm; pass --effort high")
    if not arm.endswith("-high") and effort == "high":
        raise SystemExit(f"--prompt-arm {arm} is a low-effort arm; the high-effort arm is P2-high")


def request_messages(row: dict, image_root: Path | None, extra_instruction: str) -> list[dict]:
    """The chat request for ``row``: predict's image request (the image bytes our model reads, found the same way)
    with ``extra_instruction`` after the question and the confidence instruction last."""
    messages = build_messages(row, "image", None, image_root)
    messages[0]["content"][-1]["text"] += extra_instruction + CONFIDENCE_INSTRUCTION
    return messages


def sent_image_sha256(messages: list[dict]) -> str | None:
    """SHA-256 of the image bytes a request carries; None for a request without an image."""
    content = messages[0]["content"]
    if isinstance(content, str):
        return None
    url = content[0]["image_url"]["url"]
    return hashlib.sha256(base64.b64decode(url.split(",", 1)[1])).hexdigest()


def recorded_spend(rows: list[dict]) -> float:
    return sum(r.get("cost_usd") or 0.0 for r in rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", type=Path, required=True, help="a split JSONL written by build_dataset")
    ap.add_argument("--out", type=Path, required=True, help="predictions JSONL (appended to; resumes)")
    ap.add_argument("--rows-out", type=Path, help="write the selected rows here, to pass to evaluate.py --rows")
    ap.add_argument("--model", required=True, help="e.g. anthropic/claude-opus-5.5 on OpenRouter")
    ap.add_argument("--base-url", default="https://openrouter.ai/api/v1")
    ap.add_argument("--api-key-env", default="OPENROUTER_API_KEY", help="the environment variable that holds the key")
    ap.add_argument("--effort", default="low", help="reasoning effort; 'none' sends no effort field")
    ap.add_argument("--effort-field", choices=("openrouter", "openai", "none"), default="openrouter")
    ap.add_argument("--prompt-arm", choices=PROMPT_ARMS, required=True,
                    help="the pre-registered arm, written on every answer: P1 (the question and the confidence line), "
                         "P2 (P1 with the definitions file) or P2-high (P2 at effort high)")
    ap.add_argument("--extra-instruction-file", type=Path,
                    help=f"text sent after the question and before the confidence line ({DEFINITIONS_FILE.name} for "
                         "the P2 arms); its SHA-256 is written on every answer")
    ap.add_argument("--variant", default="clean")
    ap.add_argument("--part", choices=("frozen", "fresh", "all"), default="all",
                    help="frozen or fresh: that half of the fold-10 split, picked by run_eval's own code as "
                         "run_eval --part picks it; all: every row (fold 9, other sets)")
    ap.add_argument("--split-file", type=Path, default=run_eval.SPLIT_FILE)
    ap.add_argument("--limit", type=int, default=0, help="seeded random sample of this many rows (0: all)")
    ap.add_argument("--sample-seed", type=int, default=0)
    ap.add_argument("--image-root", type=Path,
                    help="folder that relative image paths (and the images/ part of absolute ones that are not here, "
                         "such as Volume paths) are read under, as predict reads them; default: the folder of --rows")
    ap.add_argument("--image-from", default="/mnt/halo/ecg", help="older form: image path prefix in the rows")
    ap.add_argument("--image-to", default="", help="older form: local folder that replaces --image-from")
    ap.add_argument("--max-tokens", type=int, default=16000, help="room for reasoning plus the ~80-token read")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-cost", type=float, required=True, help="stop sending once this many dollars are spent")
    ap.add_argument("--shared-budget", type=Path, action="append", default=[],
                    help="another answers file paid from the same --max-cost; its recorded spend counts as spent")
    ap.add_argument("--price-in", type=float, default=0.0, help="$/M input tokens, if the endpoint reports no cost")
    ap.add_argument("--price-out", type=float, default=0.0, help="$/M output tokens, if the endpoint reports no cost")
    ap.add_argument("--provider", default="",
                    help="OpenRouter provider slug to pin (e.g. anthropic, openai, google-ai-studio): no fallbacks, "
                         "and every sent parameter must be supported, so all rows see the same serving stack")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.image_root and args.image_to:
        ap.error("--image-root replaces --image-from/--image-to; give one of the two")
    if args.part != "all" and not args.variant:
        ap.error("--part needs one --variant, as run_eval does")
    if args.effort_field == "none" and args.effort != "none":
        ap.error("--effort-field none sends no effort; pass --effort none so the answers say so")
    if args.effort_field != "openrouter" and not (args.price_in or args.price_out):
        ap.error("this endpoint reports no cost, so --max-cost needs --price-in and --price-out")
    extra, extra_sha256 = read_instruction(args.extra_instruction_file)
    check_arm(args.prompt_arm, args.effort, extra_sha256)

    image_root = None if args.image_to else (args.image_root or args.rows.parent).resolve()
    rows = select_rows(read_jsonl_tolerant(args.rows), args.variant, args.limit, args.sample_seed, args.part,
                       args.split_file)
    if args.image_to:
        rows = [remap_image(r, args.image_from, args.image_to) for r in rows]
    missing = [r for r in rows if (ref := image_ref(r)) and not resolve_image(ref, image_root).exists()]
    if missing:  # before any request: nothing is spent on a run that cannot finish
        raise SystemExit(f"{len(missing)} of {len(rows)} images are not here, e.g. ECG {missing[0]['ecg_id']} at "
                         f"{resolve_image(image_ref(missing[0]), image_root)}; pass the folder that holds images/ "
                         "as --image-root")
    if args.rows_out:
        args.rows_out.parent.mkdir(parents=True, exist_ok=True)
        args.rows_out.write_text("".join(json.dumps(r) + "\n" for r in rows))

    url = args.base_url.rstrip("/") + "/chat/completions"
    setting = {"model": args.model, "endpoint": url, "provider_pin": args.provider or None, "effort": args.effort,
               "max_tokens": args.max_tokens, "prompt_arm": args.prompt_arm, "extra_instruction_sha256": extra_sha256,
               "selection": {"part": args.part, "limit": args.limit, "sample_seed": args.sample_seed}}
    done = set()
    spent = 0.0
    if args.out.exists():
        earlier = read_jsonl_tolerant(args.out)
        resume_keys(earlier, rows, setting, args.out)  # refuses answers of another setting or to other images
        done = {(r["ecg_id"], r["variant"]) for r in earlier if not r.get("error")}  # a failed request is asked again
        spent = recorded_spend(earlier)
    for path in args.shared_budget:
        if path.exists():
            spent += recorded_spend(read_jsonl_tolerant(path))
    todo = [r for r in rows if (r["ecg_id"], r["variant"]) not in done]
    logger.info(f"{args.model} at effort {args.effort}, arm {args.prompt_arm}, part {args.part}: {len(rows)} rows, "
                f"{len(todo)} to answer, {len(done)} done, ${spent:.2f} of ${args.max_cost:.2f} spent")

    key = os.environ.get(args.api_key_env)
    if not key:
        raise SystemExit(f"set the environment variable {args.api_key_env} to the API key")
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}
    lock = threading.Lock()
    state = {"spent": spent, "stopped": False}
    args.out.parent.mkdir(parents=True, exist_ok=True)

    def run(row: dict) -> None:
        with lock:
            if state["spent"] >= args.max_cost:
                state["stopped"] = True
                return
        messages = request_messages(row, image_root, extra)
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
            "ecg_id": row["ecg_id"], "variant": row["variant"], "condition": "image", **setting,
            "model_served": resp.get("model"), "provider": resp.get("provider"),
            "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
            "image": image_ref(row), "image_sha256": sent_image_sha256(messages),
            "content": content, "raw_content": raw,
            "reasoning": message.get("reasoning"), "finish_reason": choice.get("finish_reason"),
            "statement_probs": probs, "usage": usage, "cost_usd": cost, "seconds": round(time.time() - started, 1),
            "error": error,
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
