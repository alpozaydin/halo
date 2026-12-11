"""Glimmer serving contract for inek[3]: one place for the vLLM command, the request bodies and the response parsing.

Shared by the fresh-item generator, the general-ability check and the demo. Standard library only; Pillow is
needed only for ``prepare_image``. Every constant cites its source (paths are relative to the project root
``/Users/egemert/Developer/halo-competition``; vLLM paths are inside the vllm-0.32.0 PyPI sdist).

Facts this module encodes (see research/deep/r2-serving.md for evidence):
- Serving image: public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 (team-repos/halo-private/human-docs/modal.md:321).
- With ``--reasoning-parser muse_glimmer``, ``message.content`` holds only the ``to=user`` body and
  ``message.reasoning`` the ``to=self`` body (vllm/reasoning/muse_glimmer_reasoning_parser.py:243-275).
- ``choices[0].logprobs.content`` covers EVERY generated token, reasoning and framing tokens included, and the
  final ``<|eot|>`` (vllm/entrypoints/openai/chat_completion/serving.py:984-995; vllm/v1/engine/detokenizer.py:107).
- If a request sets no reasoning effort, the Halo template writes ``Reasoning strength: high.``
  (team-repos/halo-private/jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja:79).
"""

from __future__ import annotations

import base64
import io
import itertools
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

# --------------------------------------------------------------------------------------------------------------
# Model, image and engine constants
# --------------------------------------------------------------------------------------------------------------
MODEL_ID = "meta-models/Muse-Glimmer-30B"
MODEL_REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"  # inek3/ecg/configs/pilot-lora.yaml:8
SERVING_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"  # human-docs/modal.md:321
VLLM_VERSION = "0.32.0"  # Dockerfile.vllm:14
HALO_TEMPLATE = "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"  # relative to the Halo repo
BASE_NAME = "glimmer-base"
LORA_NAME = "ecg-lora"
LORA_RANK = 64  # pilot-lora.yaml:22; vLLM accepts 1,8,16,32,64,128,256,320,512, default 16 (vllm/config/lora.py:26,33)

PATCH_PX = 28  # patch_size 14 x merge 2 (preprocessor_config.json)
MAX_IMAGE_TOKENS = 4096  # preprocessor_config.json "max_image_tokens"
# render.py:26. The team trains at "full" (build_dataset.py:115 default). 2016x1568 is also the grid the processor
# picks for an ecg-image-kit page of 2200x1700, so a raw kit page and the rendered file give the same tokens.
TRAIN_IMAGE_SIZE = (2016, 1568)
LOW_IMAGE_SIZE = (1120, 868)
JPEG_QUALITY = 92  # render.py:27

# Token ids, measured on tokenizer.json at revision 1297fd7 (probes/tok_probe.py).
TOKEN_IDS = {
    "<|begin_of_text|>": 200000, "<|end_of_text|>": 200001, "<|eom|>": 200007, "<|eot|>": 200008,
    "<|start|>": 200022, "<|message|>": 200023, "<|image_start|>": 200080, "<|image_end|>": 200081,
    "<|image|>": 200090, "<|video|>": 200091, "<|patch|>": 200092,
}
STOP_TOKEN_IDS = (200001, 200008)  # generation_config.json eos_token_id; <|eom|> (200007) is NOT a stop token
# The yes/no word after "NAME:" is the single token " yes" / " no" (probes/tok_probe.py).
YES_IDS = {" yes": 19690, "yes": 8628, " Yes": 15580, "Yes": 17313}
NO_IDS = {" no": 916, "no": 1537, " No": 3318, "No": 3775}
YES_NO_TOKEN_IDS = sorted(set(YES_IDS.values()) | set(NO_IDS.values()))

REASONING_LEVELS = ("low", "medium", "high", "xhigh")  # model card, "Reasoning Strength"
ECG_REASONING_EFFORT = "low"  # inek3/ecg/report.py:27, the level the ECG rows train at
# Base Glimmer at "low" on full-size ECGs spent median 255 / p90 379 / max 612 REASONING tokens (Alp's OpenRouter
# probe, exp/ecg-baseline/run1/results/clean_full-low.jsonl, a different single-letter prompt). The nine-line answer
# is 55 tokens plus ~8 of channel framing, so the base model needs ~445 at p90 and ~680 at max [inf]. 1536 leaves
# more than 2x headroom; the LoRA, trained on rows without reasoning, should need ~65.
ECG_MAX_TOKENS = 1536
CARD_SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 64}  # model card "Sampling Parameters"

STATEMENTS = ("SR", "AFIB", "STACH", "SBRAD", "NORM", "MI", "STTC", "CD", "HYP")  # inek3/ecg/report.py:15


# --------------------------------------------------------------------------------------------------------------
# Server command
# --------------------------------------------------------------------------------------------------------------
def serve_argv(halo_dir: str, lora_path: str | None = None, *, max_model_len: int = 8192, port: int = 8000,
               max_num_seqs: int = 64, gpu_memory_utilization: float = 0.92, chat_template: str | None = None,
               extra: list[str] | None = None) -> list[str]:
    """``vllm serve`` argv for base Glimmer (+ our LoRA) inside the Halo vLLM image. Also export VLLM_SERVER_DEV_MODE=0.

    max_model_len 8192 covers an ECG request (about 4,200 prompt tokens + ECG_MAX_TOKENS); use 65536 for the
    general-ability check. Reasoning and tool parsers are required: without them the ``to=self`` header lands in
    ``content`` and the statement probabilities of predict.py read the wrong lines.
    ``chat_template`` replaces Halo's template: the demo passes the eval's inek3/ecg/muse-glimmer-ecg-route.jinja
    (inek3/ecg/serve.sh), the only one that applies a request's ``answer_route`` kwarg; Halo's ignores it silently.
    """
    argv = [
        "vllm", "serve", MODEL_ID,
        "--revision", MODEL_REVISION,
        "--served-model-name", BASE_NAME,
        "--dtype", "bfloat16",
        "--chat-template", chat_template or str(Path(halo_dir) / HALO_TEMPLATE),
        "--reasoning-parser", "muse_glimmer",
        "--enable-auto-tool-choice", "--tool-call-parser", "muse_glimmer",
        "--max-model-len", str(max_model_len),
        "--limit-mm-per-prompt", json.dumps({"image": 1 if max_model_len <= 8192 else 8, "video": 0}),
        "--gpu-memory-utilization", str(gpu_memory_utilization),
        "--max-num-seqs", str(max_num_seqs),
        "--max-logprobs", "20",
        "--chat-template-content-format", "openai",  # what vLLM auto-detects for this template; pinned so an image
        # part renders as "<|patch|>" directly followed by the text, exactly as in training (no "\n" separator)
        "--port", str(port),
    ]
    if lora_path:
        argv += ["--enable-lora", "--max-lora-rank", str(LORA_RANK), "--max-loras", "1",
                 "--lora-modules", f"{LORA_NAME}={lora_path}"]
    return argv + list(extra or [])


# --------------------------------------------------------------------------------------------------------------
# Images: the one resize everyone shares
# --------------------------------------------------------------------------------------------------------------
def glimmer_grid(width: int, height: int, patch_px: int = PATCH_PX, max_tokens: int = MAX_IMAGE_TOKENS) -> tuple[int, int, int]:
    """The size Glimmer's processor resizes an image to and its patch-token count: (target_w, target_h, tokens).

    Exact copy of the grid rule in vllm/transformers_utils/processors/muse_glimmer.py:117-150 (the same rule as
    transformers' image_processing_muse_glimmer.smart_resize). Under the cap it only snaps each side to the
    nearest 28-px multiple (a side may grow by < 28 px, e.g. 300x200 -> 308x196); it never enlarges toward the
    cap. Above the cap it shrinks to the best aspect-matching grid with <= 4,096 patches.
    """
    nph, npw = height / patch_px, width / patch_px
    ratio = npw / nph if nph > 0 else 1.0
    if nph * npw > max_tokens:
        nph = (max_tokens / ratio) ** 0.5
        npw = nph * ratio
    cands = {(h, w) for h, w in itertools.product([math.floor(nph), math.ceil(nph)], [math.floor(npw), math.ceil(npw)])}
    cands = [(h, w) for h, w in cands if h >= 1 and w >= 1 and h * w <= max_tokens]
    if not cands:
        cands = [(max(1, round(nph)), max(1, round(npw)))]
    h, w = min(cands, key=lambda c: abs(c[0] / c[1] - height / width))
    return w * patch_px, h * patch_px, h * w


def image_prompt_tokens(width: int, height: int) -> int:
    """Prompt tokens one image costs: its patches plus <|image_start|> and <|image_end|>."""
    return glimmer_grid(width, height)[2] + 2


def prepare_image(image, size: tuple[int, int] = TRAIN_IMAGE_SIZE, fit: str = "stretch") -> bytes:
    """The one resize every client shares. Returns JPEG bytes at ``size`` (default 2016x1568, 4,032 tokens).

    - A JPEG file already at ``size`` (what build_dataset.py writes) is passed through byte for byte, as
      predict.py:51-58 sends it, so the eval sees exactly the training file.
    - Otherwise: flatten alpha on white, resize with LANCZOS, JPEG q92, as render.py:74-79 does.
    - ``fit="stretch"`` (default) is render.py's rule: ecg-image-kit pages (2200x1700, aspect 1.294) are stretched
      to 1.286, a 0.6% change. ``fit="pad"`` first pads the image on white to the target aspect, for arbitrary
      uploads (phone photos, scans in portrait), so the trace is not distorted; that is an inference, not a
      trained condition (training only saw kit pages).
    ``image`` is a path, raw bytes or a PIL image.
    """
    from PIL import Image

    if isinstance(image, (str, Path)):
        raw = Path(image).read_bytes()
    elif isinstance(image, (bytes, bytearray)):
        raw = bytes(image)
    else:
        raw = None
    page = Image.open(io.BytesIO(raw)) if raw is not None else image
    if raw is not None and page.format == "JPEG" and page.size == size and page.mode == "RGB" \
            and page.getexif().get(0x0112, 1) == 1:
        return raw
    from PIL import ImageOps

    page = ImageOps.exif_transpose(page)  # phone photos carry their rotation in EXIF only
    page = page.convert("RGBA")
    flat = Image.new("RGB", page.size, "white")
    flat.paste(page, mask=page.getchannel("A"))
    if fit == "pad":
        tw, th = size
        w, h = flat.size
        if w * th > h * tw:  # too wide: pad height
            new = (w, round(w * th / tw))
        else:
            new = (round(h * tw / th), h)
        canvas = Image.new("RGB", new, "white")
        canvas.paste(flat, ((new[0] - w) // 2, (new[1] - h) // 2))
        flat = canvas
    elif fit != "stretch":
        raise ValueError("fit must be 'stretch' or 'pad'")
    if flat.size != size:
        flat = flat.resize(size, Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    flat.save(buf, "JPEG", quality=JPEG_QUALITY)
    return buf.getvalue()


def image_part(jpeg: bytes) -> dict:
    """OpenAI image part. vLLM answers HTTP 400 to Halo's training-row part {"type": "image", "image": path}."""
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()}}


# --------------------------------------------------------------------------------------------------------------
# Request bodies
# --------------------------------------------------------------------------------------------------------------
def ecg_question(with_heart_rate: bool = False) -> str:
    """Same text as inek3/ecg/report.py:34-42 (build_question). Import that function when the team repo is on the path."""
    desc = {"SR": "sinus rhythm", "AFIB": "atrial fibrillation", "STACH": "sinus tachycardia", "SBRAD": "sinus bradycardia",
            "NORM": "normal ECG", "MI": "myocardial infarction", "STTC": "ST/T change", "CD": "conduction disturbance",
            "HYP": "hypertrophy"}
    lines = "\n".join(f"{n} ({desc[n]})" for n in STATEMENTS)
    rate = "the heart rate as 'Heart rate: <n> bpm', then " if with_heart_rate else ""
    return ("Read this 12-lead ECG. Answer each statement below with yes or no, one per line as '<NAME>: yes' or "
            f"'<NAME>: no', in this order. Then give {rate}the diagnostic superclasses present, in the order listed, "
            "as \\boxed{...}.\n" + lines)


def ecg_request(model: str, jpeg: bytes | None, question: str | None = None, *, seed: int | None = None,
                reasoning_effort: str = ECG_REASONING_EFFORT, max_tokens: int = ECG_MAX_TOKENS,
                logprobs: str | bool | None = "ids", temperature: float = 0.0, openrouter: bool = False) -> dict:
    """Plain ECG read (one free generation).

    ``logprobs``: "ids" (vLLM >= 0.32 only: ``logprob_token_ids`` scores the 8 yes/no spellings at every step, so
    P(yes) is exact), "top" (portable fallback for OpenRouter or older vLLM: ``top_logprobs`` 20, the OpenAI
    maximum and vLLM's default ``--max-logprobs``), or None. ``openrouter`` sends the effort as OpenRouter's
    ``reasoning`` object (as predict.py:167-168 does) instead of vLLM's top-level field.
    ``True``/``False`` are accepted for the v1 signature (True = "ids", False = None).
    No system message: training rows have none, so the template's default system block (with the
    "Reasoning strength: low." line) is part of the trained prompt; a client system message replaces that block.
    """
    if logprobs is True:
        logprobs = "ids"
    elif logprobs is False:
        logprobs = None
    question = question or ecg_question()
    content = [image_part(jpeg), {"type": "text", "text": question}] if jpeg is not None else question
    body = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if openrouter:
        body["reasoning"] = {"effort": reasoning_effort}
    else:
        body["reasoning_effort"] = reasoning_effort  # top-level: vLLM forwards it into the template kwargs
    if seed is not None:
        body["seed"] = seed
    if logprobs == "ids":
        body.update(logprobs=True, logprob_token_ids=YES_NO_TOKEN_IDS)
    elif logprobs == "top":
        body.update(logprobs=True, top_logprobs=20)
    elif logprobs is not None:
        raise ValueError("logprobs must be 'ids', 'top' or None")
    return body


def statement_probe_request(model: str, jpeg: bytes | None, statement: str, answered: dict[str, bool] | None = None,
                            question: str | None = None, *, reasoning_effort: str = ECG_REASONING_EFFORT,
                            seed: int | None = None, logprobs: str = "ids") -> dict:
    """Teacher-forced P(yes) for one statement, in the trained answer format, with no reasoning.

    Prefills the answer channel up to "<STATEMENT>:" (``continue_final_message``) and asks for one token with the
    yes/no ids scored; renders "...<|start|>assistant to=user<|message|>SR: no\n...<STATEMENT>:".
    ``answered`` must hold every EARLIER statement (training always starts at SR, so a prefix that skips lines is
    off-distribution for every statement but SR). Pass the model's own greedy answers (then the result equals the
    inline read of a reasoning-free generation) or the gold labels (pure teacher forcing). The image prefix is
    shared, so prefix caching makes the nine requests per image cheap.
    """
    earlier = STATEMENTS[: STATEMENTS.index(statement)]
    missing = [n for n in earlier if n not in (answered or {})]
    if missing:
        raise ValueError(f"answered lacks earlier statements {missing}; the trained format lists all of them in order")
    answered = answered or {}
    prefix_lines = [f"{n}: {'yes' if answered[n] else 'no'}" for n in STATEMENTS[: STATEMENTS.index(statement)] if n in answered]
    prefix = "\n".join(prefix_lines + [f"{statement}:"])
    body = ecg_request(model, jpeg, question, seed=seed, reasoning_effort=reasoning_effort, max_tokens=1, logprobs=logprobs)
    body["messages"].append({"role": "assistant", "content": prefix})
    body.update(add_generation_prompt=False, continue_final_message=True)
    return body


def tool_request(model: str, messages: list[dict], tools: list[dict], *, tool_choice: str | dict = "auto",
                 reasoning_effort: str | None = "high", max_tokens: int = 4096, seed: int | None = None,
                 sampling: dict | None = None) -> dict:
    """A tool-calling request. Glimmer writes ATEM in a ``to=<tool>`` channel; the parser returns OpenAI tool_calls
    with JSON-string arguments. Send ``reasoning_effort`` explicitly: unset means "high" in the template."""
    body = {"model": model, "messages": messages, "tools": tools, "tool_choice": tool_choice, "max_tokens": max_tokens,
            **(sampling or CARD_SAMPLING)}
    if reasoning_effort:
        body["reasoning_effort"] = reasoning_effort
    if seed is not None:
        body["seed"] = seed
    return body


def request_seed(run_seed: int, *key) -> int:
    """Deterministic per-request seed from the run seed and an item key (e.g. ecg_id, variant, condition)."""
    import hashlib

    digest = hashlib.sha256(json.dumps([run_seed, *key]).encode()).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


# --------------------------------------------------------------------------------------------------------------
# Response parsing
# --------------------------------------------------------------------------------------------------------------
@dataclass
class Reply:
    content: str
    reasoning: str | None
    tool_calls: list[dict] = field(default_factory=list)
    finish_reason: str | None = None
    truncated: bool = False
    tokens: list[dict] = field(default_factory=list)
    usage: dict | None = None


def parse_reply(reply: dict) -> Reply:
    """Read one chat completion. Accepts ``reasoning`` (vLLM 0.32) and ``reasoning_content`` (older servers)."""
    choice = reply["choices"][0]
    msg = choice.get("message") or {}
    calls = []
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        args = fn.get("arguments")
        try:
            args = json.loads(args) if isinstance(args, str) else args
        except json.JSONDecodeError:
            pass
        calls.append({"name": fn.get("name"), "arguments": args})
    fr = choice.get("finish_reason")
    return Reply(content=msg.get("content") or "", reasoning=msg.get("reasoning") or msg.get("reasoning_content"),
                 tool_calls=calls, finish_reason=fr, truncated=fr == "length",
                 tokens=(choice.get("logprobs") or {}).get("content") or [], usage=reply.get("usage"))


ANSWER_HEADER = "to=user<|message|>"
_YES = {"yes"}
_NO = {"no"}


def answer_start(tokens: list[dict], content: str) -> int | None:
    """Character offset in the joined token text where the ``to=user`` answer body starts, or None.

    Anchors on the last ``to=user<|message|>`` header (the reasoning parser keeps special tokens, so it is in the
    token text); falls back to the last occurrence of ``content``. Returns None rather than 0 when neither is found,
    so reasoning lines are never read as the answer.
    """
    text = "".join(t["token"] for t in tokens)
    pos = text.rfind(ANSWER_HEADER)
    if pos >= 0:
        return pos + len(ANSWER_HEADER)
    if content.strip():
        pos = text.rfind(content.strip())
        if pos >= 0:
            return pos
    return None


def statement_probs(tokens: list[dict], content: str, statements=STATEMENTS) -> dict[str, float | None]:
    """P(yes) per statement from one generation's logprobs, renormalised over yes/no.

    Works with ``top_logprobs`` (as predict.py sends) and with ``logprob_token_ids`` (exact, never drops "no" out of
    a top-k list). None where the line is missing or the answer could not be located.
    """
    probs: dict[str, float | None] = dict.fromkeys(statements)
    start = answer_start(tokens, content)
    if start is None:
        return probs
    text = "".join(t["token"] for t in tokens)
    starts, off = [], 0
    for t in tokens:
        starts.append(off)
        off += len(t["token"])
    for name in statements:
        # Search the answer slice so "^" anchors at its first line too (search(text, pos) does not anchor at pos).
        m = re.compile(rf"(?m)^[ \t]*{re.escape(name)}[ \t]*:").search(text[start:])
        if not m:
            continue
        after = start + m.end()
        idx = next((i for i, s in enumerate(starts) if s + len(tokens[i]["token"]) > after and tokens[i]["token"].strip()), None)
        if idx is None:
            continue
        probs[name] = yes_no_prob(tokens[idx])
    return probs


def yes_no_prob(entry: dict) -> float | None:
    """P(yes) at one logprobs entry, renormalised over the yes/no spellings among its alternatives.

    Reads the entry's ``top_logprobs`` AND the sampled token itself (the sampled token is not always inside a top-k
    list), counts each distinct token string once, and skips alternatives without a logprob. None if neither yes nor
    no is present.
    """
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


def probe_prob(reply: dict) -> float | None:
    """P(yes) from a ``statement_probe_request`` reply: the first generated token's entry."""
    tokens = parse_reply(reply).tokens
    return yes_no_prob(tokens[0]) if tokens else None
