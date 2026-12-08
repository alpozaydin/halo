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


def build_request(model: str, item, seed: int, max_tokens: int, sampling: str, effort: str) -> dict[str, Any]:
    return general_request(model, item.messages, tools=item.tools, max_tokens=max_tokens,
                           seed=request_seed(item.bench, item.id, seed), effort=effort, sampling=sampling)


def _error(msg: str) -> dict[str, Any]:
    return {"content": "", "reasoning": "", "tool_calls": [], "finish_reason": "error", "error": msg[:500],
            "prompt_tokens": None, "completion_tokens": None}


class VLLMClient:
    def __init__(self, base_url: str, api_key: str = "EMPTY", concurrency: int = 256, timeout: float = 3600.0,
                 retries: int = 3):
        import httpx

        self.base = base_url.rstrip("/")
        self.http = httpx.AsyncClient(timeout=timeout, headers={"Authorization": f"Bearer {api_key}"},
                                      limits=httpx.Limits(max_connections=concurrency,
                                                          max_keepalive_connections=concurrency))
        self.sem = asyncio.Semaphore(concurrency)
        self.retries = retries

    async def complete(self, body: dict[str, Any]) -> dict[str, Any]:
        async with self.sem:
            last = "no attempt"
            for attempt in range(self.retries + 1):
                t0 = time.monotonic()
                try:
                    r = await self.http.post(f"{self.base}/chat/completions", json=body)
                    if r.status_code == 200:
                        out = parse(r.json())
                        out["latency_s"] = round(time.monotonic() - t0, 3)
                        return out
                    last = f"HTTP {r.status_code}: {r.text[:300]}"
                    if 400 <= r.status_code < 500:  # a bad request will not get better; record it as an error row
                        break
                except Exception as e:  # network: back off and retry
                    last = repr(e)
                await asyncio.sleep(min(2 ** attempt, 30))
            return _error(last)

    async def models(self) -> list[str]:
        r = await self.http.get(f"{self.base}/models")
        r.raise_for_status()
        return [m["id"] for m in r.json()["data"]]

    async def aclose(self):
        await self.http.aclose()
