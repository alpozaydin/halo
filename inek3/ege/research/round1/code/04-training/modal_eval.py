"""DRAFT (inek[3], research/04-training). Score base Glimmer and a LoRA on the ECG eval set with vLLM on Modal.

Not run yet. The eval harness itself (question templates, metrics, the jury's one eval command) is Alp's; this
draft shows the serving side and a minimal scorer so the training loop can be checked end to end.

Serving facts it relies on (Halo docs, competition branch d1828363):
  - Halo's vLLM image for 1.3.0, with the Modal client installed into it, or Modal's startup fails with
    `No module named 'grpclib'` (human-docs/modal.md:318-341, issue #350).
  - Use `python3 -m pip`: the image had no `python` on PATH (issue #402).
  - `--reasoning-parser muse_glimmer --tool-call-parser muse_glimmer --chat-template <recipe template>`, else the
    `to=self` header lands in the content (muse-glimmer.md:43).
  - `--enable-lora --max-lora-rank 64 --lora-modules ecg=<dir>` and `--revision <base commit>`; vLLM reads no
    revision or template from the adapter dir (checkpoints.md, "LoRA adapters on vLLM").
  - Images go as `image_url` data URIs; a training row's `image` part gets HTTP 400 (dataset-formats.md:216-218).
  - vLLM 0.32.0 applies NO tower/projector LoRA on Glimmer: serve plan-B (all-linear) adapters merged, passing the
    merged directory as --model and no LoRA flags.

Eval rows (JSONL on the data Volume): {"id", "task", "messages": [system, user(text + {"type":"image"})],
"image": "<path relative to the jsonl>", "label": "..."}. The system message carries "Reasoning strength: low."
exactly as in training, so the chat template renders the same prompt the model trained on.

Usage:
  modal run competition/ecg/modal_eval.py --eval-file ecg-eval-v1/eval.jsonl --adapter /mnt/runs/pilot-a/checkpoint-250
  modal run competition/ecg/modal_eval.py --eval-file ecg-eval-v1/eval.jsonl                 # base model only
  modal run competition/ecg/modal_eval.py --eval-file ... --adapter inek3/glimmer-ecg-v1      # adapter by hub id
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import modal

VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"  # human-docs/modal.md:321
MODEL_ID = "meta-models/Muse-Glimmer-30B"
MODEL_REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"
TEMPLATE_LOCAL = Path(os.environ.get("HALO_REPO", Path(__file__).resolve().parents[2])) / (
    "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"
)
TEMPLATE_REMOTE = "/opt/ecg/muse-glimmer-reasoning-effort.jinja"

HF_MOUNT, DATA_MOUNT, RUNS_MOUNT = "/mnt/hf", "/mnt/data", "/mnt/runs"
hf_volume = modal.Volume.from_name("ecg-hf-cache", create_if_missing=True, version=2)
data_volume = modal.Volume.from_name("ecg-data", create_if_missing=True, version=2)
runs_volume = modal.Volume.from_name("ecg-runs", create_if_missing=True, version=2)

app = modal.App("inek3-ecg-eval")

vllm_image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])
    .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
    .env(
        {
            "VLLM_SERVER_DEV_MODE": "0",  # no weight-sync/dev routes on an answering server (modal.md:348-352)
            "HF_HOME": HF_MOUNT,
            "HF_HUB_DISABLE_TELEMETRY": "1",
        }
    )
    .add_local_file(str(TEMPLATE_LOCAL), TEMPLATE_REMOTE, copy=True)
)

ANSWER_RE = re.compile(r"Answer:\s*([A-Za-z0-9_\-+ ,./]+?)\s*$", re.MULTILINE)


def parse_answer(text: str) -> str | None:
    """The last 'Answer: X' line of the visible (to=user) content; None when the reply has no such line."""
    matches = ANSWER_RE.findall(text or "")
    return matches[-1].strip().upper() if matches else None


def _image_part(path: Path) -> dict:
    mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    data = base64.b64encode(path.read_bytes()).decode()
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}}


def _to_request_messages(row: dict, base_dir: Path) -> list[dict]:
    """Training rows hold {"type": "image"} placeholders; the server takes image_url parts."""
    messages = []
    for message in row["messages"]:
        content = message["content"]
        if isinstance(content, list):
            parts = []
            for part in content:
                if part.get("type") == "image":
                    parts.append(_image_part(base_dir / row["image"]))
                else:
                    parts.append({"type": "text", "text": part["text"]})
            content = parts
        messages.append({"role": message["role"], "content": content})
    return messages


def _wait_healthy(url: str, process: subprocess.Popen, timeout_s: int = 1800) -> None:
    import urllib.request

    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"vllm serve exited with {process.returncode} before it was healthy")
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=5) as response:
                if response.status == 200:
                    return
        except Exception:
            pass
        time.sleep(5)
    raise TimeoutError("vllm serve not healthy in time")


@app.function(
    image=vllm_image,
    gpu="B200",
    cpu=16.0,
    memory=131072,
    volumes={HF_MOUNT: hf_volume, DATA_MOUNT: data_volume, RUNS_MOUNT: runs_volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=2 * 3600,  # the jury's limit is 2 h per seed, grading included (discord.md)
)
def evaluate(
    eval_file: str,
    adapter: str = "",
    merged_model: str = "",
    seeds: list[int] | None = None,
    temperature: float = 0.0,
    max_tokens: int = 1024,
    concurrency: int = 64,
) -> dict:
    import aiohttp  # shipped with vLLM

    seeds = seeds or [0]
    model = merged_model or MODEL_ID
    command = [
        "vllm", "serve", model,
        "--served-model-name", "base",
        "--max-model-len", "8192",
        "--limit-mm-per-prompt", json.dumps({"image": 1}),
        "--gpu-memory-utilization", "0.90",
        "--reasoning-parser", "muse_glimmer",
        "--tool-call-parser", "muse_glimmer",
        "--chat-template", TEMPLATE_REMOTE,
        "--port", "8000",
    ]  # fmt: skip
    if not merged_model:
        command += ["--revision", MODEL_REVISION]
    if adapter:
        command += ["--enable-lora", "--max-lora-rank", "64", "--lora-modules", f"ecg={adapter}"]
    started = time.time()
    server = subprocess.Popen(command)
    _wait_healthy("http://127.0.0.1:8000", server)
    load_s = time.time() - started

    eval_path = Path(DATA_MOUNT) / eval_file
    rows = [json.loads(line) for line in eval_path.read_text().splitlines() if line.strip()]
    served_name = "ecg" if adapter else "base"

    async def one(session: aiohttp.ClientSession, row: dict, seed: int, gate: asyncio.Semaphore) -> dict:
        body = {
            "model": served_name,
            "messages": _to_request_messages(row, eval_path.parent),
            "temperature": temperature,
            "max_tokens": max_tokens,
            "seed": seed,
        }
        if temperature > 0:
            body.update({"top_p": 0.95, "top_k": 64})  # the model card's sampling settings
        async with gate:
            async with session.post("http://127.0.0.1:8000/v1/chat/completions", json=body) as response:
                payload = await response.json()
        message = payload["choices"][0]["message"]
        content = message.get("content") or ""
        predicted = parse_answer(content)
        return {
            "id": row["id"],
            "task": row["task"],
            "seed": seed,
            "label": str(row["label"]).upper(),
            "predicted": predicted,
            "correct": predicted == str(row["label"]).upper(),
            "content": content,
            "reasoning_chars": len(message.get("reasoning_content") or message.get("reasoning") or ""),
            "completion_tokens": payload.get("usage", {}).get("completion_tokens"),
        }

    async def run_all() -> list[dict]:
        gate = asyncio.Semaphore(concurrency)
        timeout = aiohttp.ClientTimeout(total=1800)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            tasks = [one(session, row, seed, gate) for seed in seeds for row in rows]
            return await asyncio.gather(*tasks)

    scored_started = time.time()
    results = asyncio.run(run_all())
    server.terminate()

    by_task_seed: dict[tuple[str, int], list[bool]] = defaultdict(list)
    for result in results:
        by_task_seed[(result["task"], result["seed"])].append(result["correct"])
    summary = {
        f"{task}/seed{seed}": {"n": len(v), "accuracy": round(sum(v) / len(v), 4)}
        for (task, seed), v in sorted(by_task_seed.items())
    }
    unparsed = sum(r["predicted"] is None for r in results)
    report = {
        "model": model,
        "adapter": adapter or None,
        "eval_file": eval_file,
        "temperature": temperature,
        "seeds": seeds,
        "summary": summary,
        "unparsed": unparsed,
        "server_load_seconds": round(load_s, 1),
        "scoring_seconds": round(time.time() - scored_started, 1),
    }
    tag = (Path(adapter).parent.name + "-" + Path(adapter).name) if adapter else ("merged" if merged_model else "base")
    out = Path(RUNS_MOUNT) / "evals" / f"{tag}-{int(time.time())}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    (out / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results))
    runs_volume.commit()
    return report


@app.local_entrypoint()
def main(
    eval_file: str,
    adapter: str = "",
    merged_model: str = "",
    seeds: str = "0",
    temperature: float = 0.0,
) -> None:
    report = evaluate.remote(
        eval_file,
        adapter=adapter,
        merged_model=merged_model,
        seeds=[int(s) for s in seeds.split(",")],
        temperature=temperature,
    )
    print(json.dumps(report, indent=2))
