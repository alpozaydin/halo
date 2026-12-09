"""Async client for a vLLM OpenAI-compatible server serving Glimmer and the LoRA under two names.

r2 change: requests are built and replies parsed by r2-serving's contract module (via geneval.serving), and sent as
raw JSON with httpx, so the body on the wire is exactly the dict we built (no SDK `extra_body` merging) and the reply
is read as JSON (`message.reasoning`, CONTRACT item 5). Only `content` (and `tool_calls`) is scored.
"""

from __future__ import annotations

import asyncio
import hashlib
import time
from typing import Any

from .serving import general_request, parse


def request_seed(bench: str, item_id: str, seed: int) -> int:
    """A stable 31-bit seed per (bench, item, seed index), the same for every model and every effort."""
    h = hashlib.sha256(f"{bench}|{item_id}|{seed}".encode()).hexdigest()
    return int(h[:8], 16) & 0x7FFFFFFF


def _scorer_of(item) -> str:
    from .config import BENCHES

    b = BENCHES.get(item.bench)
    return b.scorer if b else ""


def build_request(model: str, item, seed: int, max_tokens: int, sampling: str, effort: str) -> dict[str, Any]:
    return general_request(model, item.messages, tools=item.tools, max_tokens=max_tokens,
                           seed=request_seed(item.bench, item.id, seed), effort=effort, sampling=sampling)


def _error(msg: str) -> dict[str, Any]:
    return {"content": "", "reasoning": "", "tool_calls": [], "finish_reason": "error", "error": msg[:500],
            "prompt_tokens": None, "completion_tokens": None}


def _timeout(msg: str, latency: float) -> dict[str, Any]:
    """r3: a request the server did not finish within the client timeout. NOT an error row (split_errors would drop
    the item from both sides and hide the runaway) and NOT retried (the retry resends the same seed and would loop
    again): it is recorded as finish_reason "timeout", which the r3 runaway rule scores 0 for either model."""
    return {"content": "", "reasoning": "", "tool_calls": [], "finish_reason": "timeout", "error": msg[:500],
            "prompt_tokens": None, "completion_tokens": None, "latency_s": round(latency, 3)}


RAW_KEEP_IDS = 2000  # token ids kept from each end of a runaway reply (return_token_ids)


def raw_ids_excerpt(token_ids: list[int] | None) -> dict[str, Any] | None:
    """Head and tail token ids of a runaway reply, enough to decode offline what the parser did not report."""
    if not token_ids:
        return None
    if len(token_ids) <= 2 * RAW_KEEP_IDS:
        return {"n": len(token_ids), "head": list(token_ids), "tail": []}
    return {"n": len(token_ids), "head": list(token_ids[:RAW_KEEP_IDS]), "tail": list(token_ids[-RAW_KEEP_IDS:])}


class VLLMClient:
    # r3: timeout 3600 -> 7200 s. A 65,536-token runaway decodes at ~57 tok/s alone (probe row 3540: 1,141 s) but
    # slower when 256 requests share the GPU; 3,600 s could cut a legitimate long answer under load.
    def __init__(self, base_url: str, api_key: str = "EMPTY", concurrency: int = 256, timeout: float = 7200.0,
                 retries: int = 3, raw_on_runaway: bool = False):
        import httpx

        self.base = base_url.rstrip("/")
        self.root = self.base[: -len("/v1")] if self.base.endswith("/v1") else self.base  # /tokenize lives here
        self.http = httpx.AsyncClient(timeout=timeout, headers={"Authorization": f"Bearer {api_key}"},
                                      limits=httpx.Limits(max_connections=concurrency,
                                                          max_keepalive_connections=concurrency))
        self.sem = asyncio.Semaphore(concurrency)
        self.retries = retries
        self.raw_on_runaway = raw_on_runaway
        self._tok_cache: dict[str, list[int]] = {}

    async def _post(self, path: str, body: dict[str, Any], root: bool = False) -> tuple[dict | None, dict | None]:
        """(reply JSON, None) or (None, error/timeout response). Retries network errors and 5xx, never timeouts."""
        import httpx

        last = "no attempt"
        for attempt in range(self.retries + 1):
            t0 = time.monotonic()
            try:
                r = await self.http.post(f"{self.root if root else self.base}{path}", json=body)
                if r.status_code == 200:
                    reply = r.json()
                    reply["_latency_s"] = round(time.monotonic() - t0, 3)
                    return reply, None
                last = f"HTTP {r.status_code}: {r.text[:300]}"
                if 400 <= r.status_code < 500:  # a bad request will not get better; record it as an error row
                    break
            except httpx.ReadTimeout as e:  # the server took the request and never finished it: a runaway
                return None, _timeout(f"timeout: {e!r}", time.monotonic() - t0)
            # connect/pool/write timeouts fall through to the generic retry below: the request never ran
            except Exception as e:  # network: back off and retry
                last = repr(e)
            await asyncio.sleep(min(2 ** attempt, 30))
        return None, _error(last)

    async def complete(self, body: dict[str, Any]) -> dict[str, Any]:
        async with self.sem:
            if self.raw_on_runaway:
                body = {**body, "return_token_ids": True}  # vLLM 0.32 chat_completion/protocol.py:423
            reply, err = await self._post("/chat/completions", body)
            if err is not None:
                return err
            out = parse(reply)
            out["latency_s"] = reply["_latency_s"]
            if self.raw_on_runaway and (out.get("finish_reason") == "length" or
                                        (out.get("completion_tokens") or 0) > 32768):
                out["raw_ids"] = raw_ids_excerpt(((reply.get("choices") or [{}])[0]).get("token_ids"))
            return out

    async def forced(self, model: str, item, mode: str, *, effort: str, seed: int, sampling: str,
                     max_tokens: int | None, max_model_len: int) -> dict[str, Any]:
        """r3 forced channel / routing probe (geneval.forced): /tokenize the chat prompt, append the header ids,
        POST /v1/completions. The rendered prompt does not depend on the model, so it is cached per (item, effort)."""
        from . import forced as F

        async with self.sem:
            key = f"{item.bench}|{item.id}|{effort}"
            if key not in self._tok_cache:
                rep, err = await self._post("/tokenize", F.tokenize_body(model, item, effort), root=True)
                if err is not None:
                    return err
                self._tok_cache[key] = rep["tokens"]
            stub = F.DIRECT_STUB.get(_scorer_of(item), "") if mode == "user_direct" else ""
            stub_ids: list[int] = []
            if stub:
                rep, err = await self._post("/tokenize", {"model": model, "prompt": stub, "add_special_tokens": False},
                                            root=True)
                if err is not None:
                    return err
                stub_ids = rep["tokens"]
            body = F.completion_body(model, self._tok_cache[key], mode, seed=seed, sampling=sampling,
                                     max_tokens=max_tokens, max_model_len=max_model_len, stub_ids=stub_ids)
            reply, err = await self._post("/completions", body)
            if err is not None:
                return err
            out = F.completion_to_response(mode, reply, stub)
            out["latency_s"] = reply["_latency_s"]
            out["forced_prompt_tokens"] = len(body["prompt"])
            return out

    async def models(self) -> list[str]:
        r = await self.http.get(f"{self.base}/models")
        r.raise_for_status()
        return [m["id"] for m in r.json()["data"]]

    async def aclose(self):
        await self.http.aclose()
