"""Forced channel and routing probe (r3; requested by agent F, supervision/agent-notes/r3-forgetting.md "Request to
agent R" items 1-2; F's reference: research/deep/r3/forgetting/forced_prefix.py).

The chat endpoint lets the model pick its channel after the generation prompt "<|start|>assistant". These modes pin
it, to separate "the adapter skips reasoning" from "the adapter lost the skill":

  none         the normal chat path (geneval.client); the default
  self         append " to=self<|message|>" -> the model must open a reasoning turn
  user         append " to=user<|message|>" -> answer with no reasoning turn (it may still write working)
  user_direct  "user" plus an answer stub ("\\boxed{" for math, "Answer: " for MCQ) -> no working at all
  route        append " to", generate 1 token with top-20 logprobs -> P(=self), P(=user), P(= : a tool name follows)

How a forced request is built (differences from F's draft are marked *):
 1.* The prompt ids come from the SAME server's /tokenize with the chat messages, tools and the reasoning effort as
    chat_template_kwargs (vLLM 0.32 serve/tokenize/protocol.py: TokenizeChatRequest has messages, tools,
    add_generation_prompt, chat_template_kwargs). So the forced prompt is the chat prompt token for token, rendered
    by the template the server was started with; no offline renderer, no tokenizer download, no jinja drift.
 2. The header ids are appended and POSTed to /v1/completions as a token-id prompt, with skip_special_tokens false,
    stop on <|end_of_text|>/<|eot|> (glimmer_serving.STOP_TOKEN_IDS; <|eom|> is not a stop), the same per-item seed.
 3.* max_tokens is ALWAYS sent: vLLM's CompletionRequest defaults max_tokens to 16 (completion/protocol.py:63), unlike
    chat. With no cap requested (the jury-default leg) we send max_model_len - prompt, which is what chat does.
 4.* Sampling is always explicit (card values) on the "jury" preset: both endpoints take generation_config defaults
    (completion/serving.py:80, chat_completion/serving.py:175), but stating them removes the doubt.
 5.* The route probe (review 17 B1, same fix as agent F's review 14 B2) reads DECODED pieces, not token ids: tool
    names BPE-merge with "=" into one token ("=get" 61320, "=find" 112202, "=list" 104084, "=default" 183168), so
    "=self" -> p_self, "=user" -> p_user and ANY other piece starting with "=" -> p_tool. The raw top 5 pieces are
    kept per row. Route requests are greedy and unfiltered (T 0, top_p 1, top_k -1): the logprobs are the
    measurement, and the chat variant needs the first token to be the argmax " to".
Image items are refused (TokenizeChatRequest would need the image; the discriminating run is text-only).

Unverified until a GPU smoke (3 items): that /tokenize ids + header equal what the chat path renders (check: the
chat row's prompt_tokens == len(tokenize ids) on the same item), and LoRA names on /v1/completions.
"""

from __future__ import annotations

import math
import re
from typing import Any

from .serving import SAMPLING, effort_or_none, gs

MODES = ("none", "self", "user", "user_direct", "route")
# Token ids measured by agent F on the offline Glimmer tokenizer (research/deep/r3/forgetting/render_out.txt) and
# re-checked here in tests/test_r3.py against ~/Developer/halo-competition-backup/r2-data/dl-r2-glimmer-tok.
HEADER_TEXT = {"self": " to=self<|message|>", "user": " to=user<|message|>", "user_direct": " to=user<|message|>",
               "route": " to"}
HEADER_IDS = {"self": [328, 19669, 200023], "user": [328, 76976, 200023], "user_direct": [328, 76976, 200023],
              "route": [328]}
ROUTE_IDS = {"self": 19669, "user": 76976, "tool": 41}  # reference only; route_probs classifies decoded pieces
GREEDY = {"temperature": 0.0, "top_p": 1.0, "top_k": -1}
DIRECT_STUB = {"math_numeric": "\\boxed{", "math_symbolic": "\\boxed{", "mcq": "Answer: "}
SEG = re.compile(r"<\|start\|>assistant to=([^<\s]+)<\|message\|>(.*?)(?=<\|eom\|>|<\|eot\|>|<\|end_of_text\|>|$)",
                 re.S)
CARD = {k: v for k, v in SAMPLING["recommended"].items()}


def check_mode(mode: str) -> str:
    if mode not in MODES:
        raise ValueError(f"force-prefix mode {mode!r} not in {MODES}")
    return mode


def has_image(item) -> bool:
    for m in item.messages:
        c = m.get("content")
        if isinstance(c, list) and any(isinstance(p, dict) and p.get("type") == "image_url" for p in c):
            return True
    return False


def tokenize_body(model: str, item, effort: str | None) -> dict[str, Any]:
    """The /tokenize request that renders exactly the chat prompt of ``item`` (generation prompt included)."""
    if has_image(item):
        raise ValueError(f"{item.bench}/{item.id}: forced modes are text-only")
    body: dict[str, Any] = {"model": model, "messages": item.messages, "add_generation_prompt": True,
                            "add_special_tokens": False}
    if item.tools:
        body["tools"] = item.tools
    level = effort_or_none(effort)
    if level:
        body["chat_template_kwargs"] = {"reasoning_effort": level}
    return body


def completion_body(model: str, prompt_ids: list[int], mode: str, *, seed: int, sampling: str,
                    max_tokens: int | None, max_model_len: int, stub_ids: list[int] | None = None) -> dict[str, Any]:
    ids = list(prompt_ids) + HEADER_IDS[mode] + list(stub_ids or [])
    samp = CARD if sampling == "jury" else SAMPLING[sampling]
    body: dict[str, Any] = {"model": model, "prompt": ids, "seed": seed, "skip_special_tokens": False,
                            "stop_token_ids": list(gs.STOP_TOKEN_IDS), **samp}
    if mode == "route":
        body.update(max_tokens=1, logprobs=20, **GREEDY)  # decoded pieces (no return_tokens_as_token_ids)
    else:
        room = max_model_len - len(ids)
        body["max_tokens"] = max(1, min(max_tokens, room) if max_tokens else room)
    return body


def parse_continuation(mode: str, text: str, stub: str = "") -> dict[str, Any]:
    """A raw continuation (special tokens kept) -> the dict geneval's scorers read (F's parser, unchanged logic)."""
    from .scorers.bfcl import parse_atem

    reasoning = ""
    if mode == "self":
        cut = text.find("<|eom|>")
        reasoning, rest = (text, "") if cut < 0 else (text[:cut], text[cut + len("<|eom|>"):])
        segments = SEG.findall(rest)
    else:  # user, user_direct: the first segment is the to=user body we opened
        body = re.split(r"<\|eom\|>|<\|eot\|>|<\|end_of_text\|>", text, maxsplit=1)[0]
        segments = [("user", stub + body)] + SEG.findall(text[len(body):])
    content = next((b for r, b in reversed(segments) if r == "user"), "")
    calls = []
    for recipient, body in segments:
        if recipient not in ("user", "self") and "<atem:function_calls>" in body:
            calls.extend(parse_atem(body))
    return {"content": content.strip(), "reasoning": reasoning, "tool_calls": calls,
            "recipients": [r for r, _ in segments]}


def route_class(piece: str) -> str | None:
    """Channel of the token after " to": "=self", "=user", or any other "=..." piece (a tool name, possibly
    BPE-merged with "=")."""
    if piece == "=self":
        return "self"
    if piece == "=user":
        return "user"
    if piece.startswith("="):
        return "tool"
    return None


def route_probs(choice: dict) -> dict[str, Any]:
    """P(=self), P(=user), P(tool) from the top-20 logprobs of the single generated token, keyed by decoded piece
    (vLLM completions: {piece: logprob}). Also the raw top 5 [piece, prob], so a misclassification is visible."""
    lp = choice.get("logprobs") or {}
    top = (lp.get("top_logprobs") or [{}])[0] or {}
    out: dict[str, Any] = {"p_self": 0.0, "p_user": 0.0, "p_tool": 0.0}
    for piece, logprob in top.items():
        c = route_class(piece)
        if c:
            out[f"p_{c}"] += math.exp(logprob)
    out["p_other"] = max(0.0, 1.0 - out["p_self"] - out["p_user"] - out["p_tool"])
    out["top5"] = [[piece, round(math.exp(v), 6)] for piece, v in sorted(top.items(), key=lambda kv: -kv[1])[:5]]
    return out


def completion_to_response(mode: str, reply: dict, stub: str = "") -> dict[str, Any]:
    """A /v1/completions reply -> the response dict geneval.run records (same keys as geneval.serving.parse)."""
    ch = (reply.get("choices") or [{}])[0]
    usage = reply.get("usage") or {}
    out: dict[str, Any] = {"finish_reason": ch.get("finish_reason"), "prompt_tokens": usage.get("prompt_tokens"),
                           "completion_tokens": usage.get("completion_tokens"), "reasoning_tokens": None}
    if mode == "route":
        out.update(content="", reasoning="", tool_calls=[], **route_probs(ch))
        return out
    text = ch.get("text") or ""
    out.update(parse_continuation(mode, text, stub))
    out["raw_text"] = text
    return out


# ---- routing probe on the CHAT endpoint (ECG image prompts; agent F's request 2, second half) ------------------------
# /tokenize cannot carry the image, so for an ECG request the probe rides on the normal chat body: 2 tokens with the
# top-20 logprobs. Token 1 should be " to" (328); token 2 is the channel. If token 1 is not " to" the row says so and
# carries no probabilities (they would be conditioned on something else).
def chat_route_body(body: dict[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in body.items() if k not in ("max_tokens", "max_completion_tokens")}
    for k in ("min_p", "repetition_penalty"):
        out.pop(k, None)
    out.update(max_tokens=2, logprobs=True, top_logprobs=20, **GREEDY)
    return out


def chat_route_probs(reply: dict) -> dict[str, Any]:
    content = (((reply.get("choices") or [{}])[0].get("logprobs") or {}).get("content")) or []
    if len(content) < 2:
        return {"route_ok": False, "first_token": None}
    first = content[0].get("token", "")
    if first != " to":
        return {"route_ok": False, "first_token": first}
    top = {t["token"]: t["logprob"] for t in content[1].get("top_logprobs") or []}
    return {"route_ok": True, "first_token": first, **route_probs({"logprobs": {"top_logprobs": [top]}})}
