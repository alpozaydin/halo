"""Modal backend for the ECG photo reader demo. SKETCH: never deployed or run.

Two pieces:
  * Reader (GPU, scale to zero): one vLLM server that serves base Glimmer AND the LoRA from the same
    weights (`--enable-lora --lora-modules ecg=<adapter>`), so "base vs ours" uses the same engine,
    template and sampling. Request model="base" or model="ecg".
  * api (CPU, cheap): the public HTTPS endpoint. Fixed prompts only (it is not a general LLM proxy),
    CORS for the Space, a size cap, a per-IP rate limit, no image logging.
    - GET /v1/health reads a modal.Dict the GPU container writes; it NEVER wakes the GPU, so page views
      (the writeup lives on the same page) cost nothing.
    - POST /v1/wake spawns a ping that starts the GPU container. The page calls it when a visitor
      chooses a file, so the model boots while they look at the preview.
    - POST /v1/read answers 503 {"status": "starting"} at once while the GPU is not warm, and the page
      retries every 10 s. A request never blocks through the cold start, which also keeps it under the
      web endpoint's request time limit (check Modal's current limit before relying on long requests).

Open checks before deploying (each one is a risk listed in research/07-demo.md):
  1. The vLLM in Halo's eval image serves `MuseGlimmerForConditionalGeneration` with `--enable-lora`
     on the language-model projections. Discord: "loading the lora by hub id works" for the eval.
     If not, export a merged checkpoint and serve base and merged as two models.
  2. Copy the eval's serving flags. muse-glimmer.md: without `--reasoning-parser muse_glimmer` the
     `to=self` header lands in the content (it would break the `Answer:` parse); also
     `--tool-call-parser muse_glimmer` and `--chat-template` with the recipe's template.
  3. PROMPTS must be imported from the team's eval code, not retyped. Temperature 0.
  4. Image preprocessing (token budget 1,240 or 4,032) must match the eval setting.
  5. Parameter names (`max_containers`, `scaledown_window`, `modal.concurrent`, `modal.Dict`) are from
     Modal's docs as read on 8 Dec 2026 [`max_containers` not re-checked]; verify against the SDK version.

Deploy only with the team's go-ahead and a workspace budget set: `modal deploy serve_ecg_reader.py`
"""
import base64
import math
import os
import re
import subprocess
import time

import modal

APP_NAME = "ecg-reader"
BASE_ID = "meta-models/Muse-Glimmer-30B"
BASE_REV = "1297fd7dfeac4598948a5d15886968435c81c2b7"  # pinned by Halo's Glimmer recipes
ADAPTER_ID = os.environ.get("ECG_ADAPTER_ID", "<hf-user>/<glimmer-ecg-lora>")  # fill in
ADAPTER_REV = os.environ.get("ECG_ADAPTER_REV", "main")  # pin a sha before judging
GPU = "H100"  # bf16 weights are ~60 GB (29.78B params x 2 bytes); an 80 GB card leaves room for KV cache
SCALEDOWN_S = 10 * 60
VLLM_PORT = 8000
MAX_IMAGE_BYTES = 4 * 1024 * 1024
TEMPLATE = "/workspace/jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"  # path in the eval image

# Inherit from Halo's vLLM image so the serving stack is the eval's (Discord: own image is fine if it
# inherits from theirs). Replace the tag with the one the eval uses.
image = modal.Image.from_registry("<halo vllm image used by the eval>").pip_install("fastapi", "httpx")
hf_cache = modal.Volume.from_name("ecg-reader-hf-cache", create_if_missing=True)
vllm_cache = modal.Volume.from_name("ecg-reader-vllm-cache", create_if_missing=True)
state = modal.Dict.from_name("ecg-reader-state", create_if_missing=True)  # {"warm_until": epoch seconds}
app = modal.App(APP_NAME)

# Placeholder prompts. IMPORT THE REAL ONES FROM THE EVAL CODE.
PROMPTS = {
    "rhythm": "<eval prompt for rhythm; ends with: Answer: one of the options>",
    "rate_bpm": "<eval prompt for heart rate; ends with: Answer: <integer bpm>>",
    "superclass": "<eval prompt for superclass; ends with: Answer: one of the options>",
}
OPTIONS = {"rhythm": ["SR", "AFIB", "STACH", "SBRAD"], "superclass": ["NORM", "MI", "STTC", "CD", "HYP"]}
ANSWER_RE = re.compile(r"Answer:\s*([A-Za-z]+|\d+)\s*$", re.M)


@app.cls(
    image=image,
    gpu=GPU,
    volumes={"/root/.cache/huggingface": hf_cache, "/root/.cache/vllm": vllm_cache},
    secrets=[modal.Secret.from_name("hf-read-token")],
    scaledown_window=SCALEDOWN_S,
    timeout=10 * 60,
    max_containers=1,  # hard cap: one GPU at most, whatever the traffic
)
@modal.concurrent(max_inputs=12)
class Reader:
    @modal.enter()
    def start(self):
        import httpx
        cmd = [
            "vllm", "serve", BASE_ID, "--revision", BASE_REV, "--served-model-name", "base",
            "--enable-lora", "--max-lora-rank", "64", "--lora-modules", f"ecg={ADAPTER_ID}",
            "--reasoning-parser", "muse_glimmer", "--tool-call-parser", "muse_glimmer",
            "--chat-template", TEMPLATE,
            "--max-model-len", "8192", "--limit-mm-per-prompt", '{"image": 1}',
            "--port", str(VLLM_PORT), "--disable-log-requests",
        ]
        self.proc = subprocess.Popen(cmd)
        t0 = time.time()
        while time.time() - t0 < 9 * 60:
            try:
                if httpx.get(f"http://127.0.0.1:{VLLM_PORT}/health", timeout=2).status_code == 200:
                    self._mark_warm()
                    return
            except Exception:
                pass
            time.sleep(2)
        raise RuntimeError("vLLM did not become healthy in 9 minutes")

    def _mark_warm(self):
        state["warm_until"] = time.time() + SCALEDOWN_S - 30

    @modal.exit()
    def stop(self):
        state["warm_until"] = 0

    @modal.method()
    def ping(self) -> bool:
        self._mark_warm()
        return True

    @modal.method()
    def read(self, image_b64: str, models: list[str]) -> dict:
        import concurrent.futures as cf
        import httpx

        def ask(model: str, key: str):
            body = {
                "model": model, "temperature": 0, "max_tokens": 256,
                "logprobs": True, "top_logprobs": 10,
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
                    {"type": "text", "text": PROMPTS[key]},
                ]}],
            }
            r = httpx.post(f"http://127.0.0.1:{VLLM_PORT}/v1/chat/completions", json=body, timeout=120)
            r.raise_for_status()
            return model, key, r.json()

        out = {m: {"answers": {}, "latency_ms": 0} for m in models}
        t0 = time.time()
        with cf.ThreadPoolExecutor(8) as pool:
            for model, key, resp in pool.map(lambda mk: ask(*mk), [(m, k) for m in models for k in PROMPTS]):
                out[model]["answers"][key] = parse(key, resp)
        for m in models:  # questions run in parallel, so per-model latency is the shared wall time
            out[m]["latency_ms"] = int((time.time() - t0) * 1000)
        self._mark_warm()
        return out


def parse(key: str, resp: dict) -> dict:
    text = resp["choices"][0]["message"]["content"] or ""
    m = ANSWER_RE.search(text.strip())
    ans = m.group(1) if m else None
    if ans is not None and key == "rate_bpm":
        ans = int(ans) if ans.isdigit() else None
    rationale = text[: m.start()].strip() if m else text.strip()
    return {"answer": ans, "rationale": rationale, "raw": text, "option_probs": option_probs(key, resp)}


def option_probs(key: str, resp: dict):
    """Option probabilities at the position right after "Answer:", renormalised over the options.

    Returns None unless that position exists and EVERY option is one of its top-k tokens. That holds
    for single-token labels such as MCQ letters; multi-token words (STACH, SBRAD) will usually give
    None. Never guesses, never scans back into the rationale.
    """
    if key not in OPTIONS:
        return None
    toks = (resp["choices"][0].get("logprobs") or {}).get("content") or []
    text = ""
    for i, t in enumerate(toks):
        text += t["token"]
        if text.rstrip().endswith("Answer:") and i + 1 < len(toks):
            tops = {x["token"].strip(): x["logprob"] for x in toks[i + 1].get("top_logprobs", [])}
            if not all(o in tops for o in OPTIONS[key]):
                return None
            ps = {o: math.exp(tops[o]) for o in OPTIONS[key]}
            z = sum(ps.values())
            return {o: round(p / z, 3) for o, p in ps.items()}
    return None


def is_warm() -> bool:
    return state.get("warm_until", 0) > time.time()


@app.function(image=modal.Image.debian_slim().pip_install("fastapi"), max_containers=2)
@modal.concurrent(max_inputs=50)
@modal.asgi_app()
def api():
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import JSONResponse

    web = FastAPI()
    web.add_middleware(CORSMiddleware, allow_origin_regex=r"https://([a-z0-9-]+\.)*(hf\.space|huggingface\.co)",
                       allow_methods=["GET", "POST"], allow_headers=["content-type"])
    reader = modal.Cls.from_name(APP_NAME, "Reader")
    hits: dict[str, list[float]] = {}

    def limited(ip: str, per_min: int) -> bool:
        now = time.time()
        q = [t for t in hits.get(ip, []) if now - t < 60] + [now]
        hits[ip] = q
        return len(q) > per_min

    @web.get("/v1/health")
    def health():  # never wakes the GPU
        return {"status": "warm" if is_warm() else "cold", "models": ["base", "ecg"], "revision": ADAPTER_REV}

    @web.post("/v1/wake")
    def wake(req: Request):
        if limited(f"wake:{req.client.host if req.client else '?'}", 3):
            raise HTTPException(429, "rate limited")
        if is_warm():
            return {"status": "warm"}
        reader().ping.spawn()  # starts the GPU container; returns at once
        return {"status": "starting"}

    @web.post("/v1/read")
    async def read(req: Request):
        if limited(f"read:{req.client.host if req.client else '?'}", 6):
            raise HTTPException(429, "rate limited")
        body = await req.json()
        img = body.get("image_b64", "")
        if not img or len(img) * 3 / 4 > MAX_IMAGE_BYTES:
            raise HTTPException(413, "image missing or over 4 MB")
        base64.b64decode(img, validate=True)  # reject junk early; the bytes are never written anywhere
        if not is_warm():
            reader().ping.spawn()
            return JSONResponse({"status": "starting", "retry_after_s": 10}, status_code=503)
        models = [m for m in body.get("models", ["base", "ecg"]) if m in ("base", "ecg")]
        res = await reader().read.remote.aio(img, models)
        return {
            "schema": "ecg-read/v0", "mock": False, "stored": None, "reference": None,
            "models": {m: {"model_id": BASE_ID if m == "base" else f"{ADAPTER_ID}@{ADAPTER_REV}",
                           "readable": all((a or {}).get("answer") != "UNREADABLE" for a in res[m]["answers"].values()),
                           "latency_ms": res[m]["latency_ms"],
                           "answers": {**res[m]["answers"], "intervals": None}} for m in models},
        }

    return web
