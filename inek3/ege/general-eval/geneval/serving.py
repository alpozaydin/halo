"""Thin wrapper over r2-serving's contract module (research/deep/r2-serving/glimmer_serving.py).

geneval does not keep its own copy of the serving facts. It imports ``glimmer_serving`` and adds only what the
general check needs on top of it:

- ``general_request``: a chat request for a benchmark item. Tool items go through ``gs.tool_request`` unchanged;
  items without tools get the same body minus ``tools``/``tool_choice``. Both carry the card sampling
  (``gs.CARD_SAMPLING``), plus ``min_p`` and ``repetition_penalty`` stated explicitly, as Halo's own vLLM requests do
  (team-repos/halo-private/halo/environments/rollouts/engine_wire.py:200-210), so vLLM never fills them from the
  model's generation_config.json.
- ``effort="default"`` sends NO reasoning effort at all, which is what a client that knows nothing about Glimmer
  sends. With Halo's template (and the hub template) this renders "Reasoning strength: high." (Halo
  muse-glimmer-reasoning-effort.jinja:79; hub chat_template.jinja:84), unless the server was started with
  ``--default-chat-template-kwargs`` (CONTRACT item 4).
- ``geneval_serve_argv``: ``gs.serve_argv`` with the general-check sizes (65,536 context, 8 images, 256 sequences).

Where glimmer_serving is found: $GLIMMER_SERVING_DIR, else ../r2-serving next to this package's folder, else an
importable ``glimmer_serving`` (the Modal image copies the file next to geneval).
"""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from typing import Any


def _load_gs():
    # r3: $GLIMMER_SERVING_DIR, else the nearest ancestor's r2-serving/ (geneval/_paths.py), else an importable
    # glimmer_serving (the Modal image copies it next to geneval). r2 looked only at parents[2]/r2-serving.
    from ._paths import serving_dir

    d = serving_dir(Path(__file__).resolve().parent)
    if d is not None and str(d) not in sys.path:
        sys.path.insert(0, str(d))
    try:
        return importlib.import_module("glimmer_serving")
    except ModuleNotFoundError as e:
        raise ModuleNotFoundError(
            "glimmer_serving not found: set GLIMMER_SERVING_DIR to the folder holding glimmer_serving.py "
            f"(searched $GLIMMER_SERVING_DIR={os.environ.get('GLIMMER_SERVING_DIR')!r} and ancestors' r2-serving/)"
        ) from e


gs = _load_gs()

EFFORTS = ("default", *gs.REASONING_LEVELS)  # "default" = send nothing
EXTRA_SAMPLING = {"min_p": 0.0, "repetition_penalty": 1.0}
SAMPLING = {
    "recommended": {**gs.CARD_SAMPLING, **EXTRA_SAMPLING},
    "greedy": {"temperature": 0.0, "top_p": 1.0, "top_k": -1, **EXTRA_SAMPLING},
    # CONTRACT v3 item 5: a request that sets nothing gets generation_config.json's T 1.0 / top_p 0.95 / top_k 64,
    # effort high (template default) and no length cap (max_model_len minus prompt). "jury" sends exactly nothing,
    # which is our best guess at the jury's general check (their settings are UNKNOWN, r2-rules Q3).
    "jury": {},
}


def effort_or_none(effort: str | None) -> str | None:
    if effort in (None, "", "default"):
        return None
    if effort not in gs.REASONING_LEVELS:
        raise ValueError(f"reasoning effort {effort!r} not in {EFFORTS}")
    return effort


def general_request(model: str, messages: list[dict], *, tools: list[dict] | None = None, max_tokens: int | None,
                    seed: int | None, effort: str | None, sampling: str = "recommended") -> dict[str, Any]:
    """One benchmark request. ``effort`` in EFFORTS ("default" omits the field); ``max_tokens`` None omits the cap;
    ``sampling="jury"`` omits every sampling field."""
    level = effort_or_none(effort)
    body = gs.tool_request(model, messages, tools or [], reasoning_effort=level, max_tokens=max_tokens or 0, seed=seed,
                           sampling=SAMPLING[sampling])
    if not max_tokens:
        body.pop("max_tokens", None)
    if sampling == "jury":  # gs.tool_request falls back to CARD_SAMPLING on an empty dict; strip it again
        for k in ("temperature", "top_p", "top_k", "min_p", "repetition_penalty"):
            body.pop(k, None)
    if not tools:
        body.pop("tools", None)
        body.pop("tool_choice", None)
    return body


def parse(reply: dict) -> dict[str, Any]:
    """vLLM chat completion JSON -> the plain dict the scorers read (content = to=user body only)."""
    r = gs.parse_reply(reply)
    usage = r.usage or {}
    details = usage.get("completion_tokens_details") or {}
    return {
        "content": r.content,
        "reasoning": r.reasoning or "",
        "tool_calls": [{"name": c["name"], "arguments": c["arguments"]} for c in r.tool_calls],
        "finish_reason": r.finish_reason,
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "reasoning_tokens": details.get("reasoning_tokens"),
    }


def geneval_serve_argv(halo_dir: str, lora_path: str | None, *, port: int = 8000, max_num_seqs: int = 256,
                       extra: list[str] | None = None) -> list[str]:
    """The general-check server line (CONTRACT item 2, "General-ability check: ... --max-model-len 65536
    --limit-mm-per-prompt {"image":8,"video":0}")."""
    return gs.serve_argv(halo_dir, lora_path, max_model_len=65536, port=port, max_num_seqs=max_num_seqs,
                         extra=extra)
