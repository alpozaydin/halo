"""General-ability check on Modal in ONE command: one GPU container serves base Glimmer + the ECG LoRA with vLLM on
localhost and runs geneval against it, then compare and the pre-registered decision.

    cd research/deep/r2-geneval
    modal run modal_geneval.py::main --lora /mnt/halo/checkpoints/ecg-pilot-lora/checkpoint-100 --tier quick
    modal run modal_geneval.py::main --lora <hf-user>/<adapter> --tier full --efforts default,low --noise-floor
    modal volume get halo-runs /geneval/<run-id> ./geneval-results          # copy the results down

NOT RUN ON MODAL. r2-geneval wrote it and tested everything except the Modal and GPU parts locally (see
tests/test_modal_runner.py); the first real run should be `--tier quick --limit 20` (a probe, about 15 min of B200).

What one container does (``geneval_job``):
 1. starts ``vllm serve`` with the line r2-serving's contract defines (``geneval.serving.geneval_serve_argv`` ->
    ``glimmer_serving.serve_argv``: Halo's reasoning-effort template, muse_glimmer reasoning + tool parsers,
    ``--enable-lora --max-lora-rank 64``, 65,536 context, 8 images), bound to 127.0.0.1 only, with
    ``VLLM_SERVER_DEV_MODE=0`` (CONTRACT item 14); no API key is needed because no port leaves the container;
 2. waits for /health (fails at once if vLLM exits) and checks /v1/models lists glimmer-base and ecg-lora;
 3. per effort leg (default ``default,low``): ``geneval.run --model base,lora --seeds 3`` (+ a base noise-floor pass
    with seeds 3-5 under ``--noise-floor``), then ``geneval.compare`` and finally ``geneval.decision``;
 4. commits the Volume after every stage and every 10 minutes, so a run that hits the 24 h limit or is preempted
    keeps its rows; relaunch with the same ``--run-id`` and geneval.run skips the rows already written.

Effort legs (CONTRACT v3 item 5): ``default`` = what a Glimmer-unaware client sends (``geneval.run --jury-default``:
no reasoning_effort, no sampling fields, no max_tokens -> T 1.0, top_p 0.95, top_k 64, "Reasoning strength: high.",
unbounded length); ``low`` = the level the ECG rows train at (inek3/ecg/report.py:27), card sampling, per-bench
max_tokens; ``high``/``medium``/``xhigh`` = that level with card sampling.

The module imports without Modal installed (the pure helpers are what the tests exercise); the Modal objects are
built only when ``import modal`` works. Building them contacts nothing: images, volumes and secrets hydrate lazily
(modal 1.6.4 volume.py:721, secret.py:452) and only ``modal run`` talks to Modal.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

try:  # the local test venv has no modal; the container image and the launching machine do
    import modal
except ImportError:  # pragma: no cover - exercised by the tests' import
    modal = None

HERE = Path(__file__).resolve().parent

# ---- what goes where in the container ---------------------------------------------------------------------------
HALO_VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"  # CONTRACT item 1; human-docs/modal.md:321
TEMPLATE_REL = "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"  # glimmer_serving.HALO_TEMPLATE
MOUNT = "/mnt/halo"  # the team's Volume "halo-runs" (inek3/modal/glimmer_smoke.py:53); Glimmer's 60 GB cache lives here
HF_HOME = f"{MOUNT}/hf"  # same cache path as glimmer_smoke.py:41, so weights downloaded by the smoke run are reused
RESULTS_ROOT = f"{MOUNT}/geneval"
APP_DIR = "/opt/geneval"  # geneval/ + glimmer_serving.py
HALO_DIR = "/opt/halo-fork"  # only the template file, at its repo-relative path (serve_argv joins halo_dir + rel)
HARNESS_SITE = "/opt/geneval-site"  # the harness's own packages, isolated from vLLM's (see HARNESS_PINS)
PORT = 8000
SERVER_URL = f"http://127.0.0.1:{PORT}/v1"
SERVED = ("glimmer-base", "ecg-lora")  # glimmer_serving.BASE_NAME, LORA_NAME

# The harness runs in its own package dir, NOT in vLLM's site-packages: installing datasets/numpy/huggingface_hub
# there could move versions vLLM 0.32.0 depends on (requirements/common.txt: huggingface_hub>=1.31, numpy,
# transformers>=5.16.1,<5.20 - the image pins transformers 5.19.0, Dockerfile.vllm:9-10). `pip install --target`
# installs the whole dependency closure into HARNESS_SITE, and the harness subprocess gets
# PYTHONPATH=HARNESS_SITE:APP_DIR, which also keeps Halo's sitecustomize (vLLM patches, modal.md:327-331) out of it.
# Same pins as requirements-lock.txt (minus pytest), incl. httpx (geneval.client) and pyarrow (parquet loader).
HARNESS_PINS = (
    "datasets==5.2.0", "huggingface_hub==2.6.0", "openai==3.66.0", "numpy==2.2.6", "pillow==12.3.0",
    "langdetect==1.0.9", "nltk==3.10.4", "immutabledict==4.3.1", "packaging==26.4",
    "math-verify[antlr4_13_2]==0.9.0", "httpx==0.29.0", "pyarrow==25.0.1",
)

# ---- effort legs --------------------------------------------------------------------------------------------------
LEVELS = ("low", "medium", "high", "xhigh")


def leg_args(effort: str) -> list[str]:
    """geneval.run flags for one effort leg."""
    if effort == "default":
        return ["--jury-default"]
    if effort in LEVELS:
        return ["--effort", effort]
    raise ValueError(f"unknown effort leg {effort!r}; use default or one of {LEVELS}")


def harness_commands(server_url: str, out_dir: str, efforts: list[str], tier: str, *, seeds: int = 3,
                     noise_floor: bool = False, benches: list[str] | None = None, limit: int | None = None,
                     concurrency: int = 256, python: str = sys.executable) -> list[tuple[str, list[str]]]:
    """The (stage name, argv) list the container runs, in order. Pure, so tests can check it."""
    common = ["--tier", tier, "--server", server_url, "--out", out_dir, "--concurrency", str(concurrency)]
    for b in benches or []:
        common += ["--bench", b]
    if limit:
        common += ["--limit", str(limit)]
    mod = [python, "-m"]
    cmds: list[tuple[str, list[str]]] = []
    for e in efforts:
        leg = leg_args(e)
        cmds.append((f"run base,lora {e}", mod + ["geneval.run", "--model", "base,lora", "--seeds", str(seeds),
                                                  *leg, "--tag-suffix", f"_{e}", *common]))
        if noise_floor:  # base again with seeds 3..5: the base-vs-base noise floor at the same leg
            cmds.append((f"run noise floor {e}", mod + ["geneval.run", "--model", "base", "--seeds", str(seeds),
                                                       "--seed-offset", str(seeds), "--tag", f"base_s3_{e}",
                                                       *leg, *common]))
    for e in efforts:
        cmds.append((f"compare {e}", mod + ["geneval.compare", "--results", out_dir, "--a", f"base_{e}",
                                            "--b", f"lora_{e}"]))
        if noise_floor:
            cmds.append((f"compare noise floor {e}", mod + ["geneval.compare", "--results", out_dir,
                                                            "--a", f"base_{e}", "--b", f"base_s3_{e}"]))
    cmds.append(("decision", mod + ["geneval.decision", "--results", out_dir, "--efforts", ",".join(efforts)]
                 + (["--noise"] if noise_floor else [])))
    return cmds


# ---- server lifecycle ---------------------------------------------------------------------------------------------
def _get(url: str, timeout: float = 10.0) -> tuple[int, bytes]:
    with urllib.request.urlopen(urllib.request.Request(url), timeout=timeout) as r:
        return r.status, r.read()


def wait_for_server(server_url: str, proc=None, timeout_s: float = 2400.0, poll_s: float = 5.0,
                    clock=time.monotonic, sleep=time.sleep) -> float:
    """Poll <root>/health until 200. Raises at once if ``proc`` (the vLLM Popen) has exited, and after timeout_s.
    The port refuses connections until the weights are loaded (human-docs/modal.md:345-347). Returns seconds waited.
    The first run downloads 59.55 GB of weights into the Volume (CONTRACT item 14), hence the 40 min default."""
    root = server_url.rsplit("/v1", 1)[0]
    t0 = clock()
    while True:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"vLLM exited with code {proc.returncode} before /health answered; see its log above")
        try:
            status, _ = _get(f"{root}/health", timeout=10)
            if status == 200:
                return clock() - t0
        except Exception:
            pass
        if clock() - t0 > timeout_s:
            raise TimeoutError(f"{root}/health did not answer 200 within {timeout_s:.0f} s")
        sleep(poll_s)


def check_models(server_url: str, required=SERVED) -> list[str]:
    status, body = _get(f"{server_url}/models")
    served = [m["id"] for m in json.loads(body)["data"]]
    missing = [m for m in required if m not in served]
    if missing:
        raise RuntimeError(f"server does not serve {missing}; it serves {served} (check --lora-modules)")
    return served


def harness_env(base: dict | None = None) -> dict:
    """Environment for the harness subprocesses: its own packages first, Halo's PYTHONPATH dropped."""
    env = dict(os.environ if base is None else base)
    env["PYTHONPATH"] = f"{HARNESS_SITE}:{APP_DIR}"
    env["GLIMMER_SERVING_DIR"] = APP_DIR
    env.setdefault("NLTK_DATA", f"{HF_HOME}/nltk")
    return env


def guard_run_dir(out_dir: str, lora: str, reuse_base_from: str | None = None) -> list[str]:
    """One results folder per adapter. geneval.run skips rows already written, so relaunching a run-id with a
    DIFFERENT adapter would silently keep the old adapter's lora_* rows: refuse that. ``reuse_base_from`` (a sibling
    results folder) copies its base_* folders (base and noise floor) so a new candidate pays only for its LoRA side;
    the base rows depend only on the base model, the data revisions, the seeds and the leg. Returns copied tags."""
    import shutil

    sources = []
    if reuse_base_from:  # check before anything is written or any GPU work starts (a typo would re-run the base)
        src = Path(reuse_base_from)
        sources = [d for d in sorted(src.glob("base_*")) if d.is_dir()] if src.is_dir() else []
        if not sources:
            raise FileNotFoundError(f"--reuse-base-from: {reuse_base_from} is missing or holds no base_* folders")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    marker = out / "adapter.txt"
    if marker.exists() and marker.read_text().strip() != lora:
        raise RuntimeError(f"{out_dir} holds results for adapter {marker.read_text().strip()!r}, not {lora!r}; "
                           "use a new --run-id")
    marker.write_text(lora + "\n")
    copied = []
    for d in sources:
        if not (out / d.name).exists():
            shutil.copytree(d, out / d.name)
            copied.append(d.name)
    return copied


def run_all(server_url: str, out_dir: str, efforts: list[str], tier: str, *, seeds: int = 3,
            noise_floor: bool = False, benches: list[str] | None = None, limit: int | None = None,
            concurrency: int = 256, python: str = sys.executable, env: dict | None = None, cwd: str | None = None,
            on_stage=None, require_decision: bool = True) -> dict:
    """Everything after the server is up: run, compare, decision. Writes <out_dir>/runner.json with per-stage wall
    times and return codes. A failing run stage stops the job (raise); geneval.run resumes on relaunch.
    If geneval.decision is missing (ImportError/No module), ``require_decision=False`` records it and carries on."""
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    log = {"server_url": server_url, "efforts": efforts, "tier": tier, "seeds": seeds, "noise_floor": noise_floor,
           "benches": benches, "limit": limit, "stages": []}
    for name, argv in harness_commands(server_url, out_dir, efforts, tier, seeds=seeds, noise_floor=noise_floor,
                                       benches=benches, limit=limit, concurrency=concurrency, python=python):
        print(f"[runner] {name}: {shlex.join(argv)}", flush=True)
        t0 = time.time()
        p = subprocess.run(argv, env=env, cwd=cwd, capture_output=(name == "decision"), text=True)
        stage = {"stage": name, "argv": argv, "rc": p.returncode, "wall_s": round(time.time() - t0, 1)}
        if name == "decision" and p.returncode != 0:
            missing = "No module named geneval.decision" in (p.stderr or "")
            stage["stderr_tail"] = (p.stderr or "")[-2000:]
            print(p.stdout or "", p.stderr or "", flush=True)
            if missing and not require_decision:
                stage["skipped"] = "geneval.decision not available"
                log["stages"].append(stage)
                break
        elif name == "decision":
            print(p.stdout, flush=True)
        log["stages"].append(stage)
        Path(out_dir, "runner.json").write_text(json.dumps(log, indent=2))
        if on_stage:
            on_stage(stage)
        if p.returncode != 0:
            raise RuntimeError(f"stage {name!r} failed with code {p.returncode}")
    Path(out_dir, "runner.json").write_text(json.dumps(log, indent=2))
    return log


# ---- GPU-hours and $ ----------------------------------------------------------------------------------------------
# Output tokens per request at "high", research/06-general-eval.md §6 (round-1 estimates, NOT measured). The stub
# cannot measure them (its answers are invented); replace with `--probe <results dir>` after the 20-item GPU probe.
PRIOR_OUT_TOKENS_HIGH = {"ifeval": 1500, "ifbench": 2000, "mmlu_pro": 3000, "mmlu": 2000, "gpqa_diamond": 8000,
                         "gsm8k": 1200, "math500": 4000, "aime2026": 20000, "bfcl": 800, "mmmu_pro": 4000,
                         "mmmu_val": 3000, "chartqa": 1000, "docvqa": 800, "global_mmlu_tr": 2000}
# mmlu / mmmu_val were not in round 1: set below MMLU-Pro / MMMU-Pro (4 options, easier) [estimate].
# "low" vs "high": Alp's OpenRouter probe of base Glimmer on ECGs spent median 255 reasoning tokens at low vs ~1,265
# at high (r2-serving stub defaults, from exp/ecg-baseline/run1/results/*.jsonl), ratio ~0.2; with the answer kept
# whole we take 0.35 [estimate]. "default" (no max_tokens) = high, plus the tail max_tokens used to cut [estimate 1.1].
EFFORT_FACTOR = {"low": 0.35, "medium": 0.6, "high": 1.0, "default": 1.1, "xhigh": 1.8}
# Decode throughput for one B200 with LoRA, all requests in flight [estimate; no published vLLM number for a 30B
# dense bf16 model on B200 was found]. Anchor: NVIDIA's TensorRT-LLM reference table gives Llama 3.3 70B FP4 on one
# B200 3,270 output tok/s/GPU at 1024 in / 8192 out and 6,943 at 1024/1024
# (https://nvidia.github.io/TensorRT-LLM/1.2.0/developer-guide/perf-overview.html). Glimmer bf16 moves ~60 GB of
# weights per decode step (vs ~35 GB for 70B FP4), but its KV is tiny (13 full-attention layers x 2 KV heads,
# CONTRACT item 14), so batches can be large; vLLM + LoRA kernels cost extra. Range 2,500 / 4,500 / 8,000.
TOK_S = {"low": 2500.0, "central": 4500.0, "high": 8000.0}
PREFILL_TOK_S = 40000.0  # [estimate] prefill is compute-bound and far faster than decode; it is <5% of the total
USD_PER_S_B200 = 0.002081  # https://modal.com/pricing, read 2026-12-08 -> $7.49/h
STARTUP_S = {"cold": 25 * 60, "warm": 6 * 60}  # [estimate] cold: 59.55 GB from HF into the Volume + load + graphs


def _probe_means(probe_dir: Path) -> tuple[dict, dict]:
    out, inp = {}, {}
    for f in probe_dir.glob("*/*.jsonl"):
        for line in f.open():
            r = json.loads(line)
            if r.get("finish_reason") == "error":
                continue
            out.setdefault(r["bench"], []).append(r.get("completion_tokens") or 0)
            inp.setdefault(r["bench"], []).append(r.get("prompt_tokens") or 0)
    mean = lambda d: {k: sum(v) / len(v) for k, v in d.items() if v}  # noqa: E731
    return mean(out), mean(inp)


def estimate(tier: str, efforts: list[str], *, seeds: int = 3, models: int = 2, noise_floor: bool = False,
             probe_dir: Path | None = None, prompt_tokens: dict | None = None, startup: str = "warm",
             benches: list[str] | None = None) -> dict:
    """Tokens, GPU-hours and $ for one runner invocation. ``probe_dir``: a geneval results dir whose rows give
    measured per-bench completion (and prompt) tokens; its effort is taken as already applied (no factor)."""
    sys.path.insert(0, str(HERE))
    from geneval.config import benches_for, subset_size

    measured_out, measured_in = _probe_means(probe_dir) if probe_dir else ({}, {})
    prompt_tokens = {**(prompt_tokens or {}), **measured_in}
    rows, tot_out, tot_in = [], 0.0, 0.0
    sides = models + (1 if noise_floor else 0)
    for b in benches_for(tier, benches):
        n = subset_size(b, tier)
        for e in efforts:
            per = measured_out.get(b.name) or PRIOR_OUT_TOKENS_HIGH.get(b.name, 2000) * EFFORT_FACTOR[e]
            req = n * seeds * sides
            o, i = per * req, prompt_tokens.get(b.name, 400) * req
            rows.append({"bench": b.name, "effort": e, "items": n, "requests": req, "out_per_req": round(per),
                         "out_tokens": o, "in_tokens": i})
            tot_out += o
            tot_in += i
    hours = {k: (tot_out / v + tot_in / PREFILL_TOK_S + STARTUP_S[startup]) / 3600 for k, v in TOK_S.items()}
    return {"tier": tier, "efforts": efforts, "seeds": seeds, "sides": sides, "rows": rows,
            "out_tokens": tot_out, "in_tokens": tot_in, "hours": hours,
            "usd": {k: h * 3600 * USD_PER_S_B200 for k, h in hours.items()},
            "source_out_tokens": "probe (measured)" if measured_out else "round-1 priors (estimate)"}


def format_estimate(est: dict) -> str:
    lines = [f"tier {est['tier']}, legs {','.join(est['efforts'])}, {est['seeds']} seeds x {est['sides']} model runs; "
             f"output tokens from {est['source_out_tokens']}",
             f"output {est['out_tokens'] / 1e6:.1f}M tokens, prompt {est['in_tokens'] / 1e6:.1f}M tokens",
             "B200 hours (2.5k / 4.5k / 8k out tok/s): " + " / ".join(f"{est['hours'][k]:.2f}" for k in TOK_S),
             "USD at $0.002081/s: " + " / ".join(f"{est['usd'][k]:.0f}" for k in TOK_S)]
    return "\n".join(lines)


# ---- Modal ------------------------------------------------------------------------------------------------------
if modal is not None:
    _LOCAL = modal.is_local()
    # Local sources (resolved on the launching machine only; inside the container these paths are never read).
    # Inside the container this file sits at /root, where HERE.parents[2] does not exist (same guard as
    # inek3/modal/ecg_pipeline.py:25); the mounts were resolved on the launching machine.
    if _LOCAL:
        _HALO_LOCAL = Path(os.environ.get("HALO_DIR", HERE.parents[2] / "team-repos" / "halo-private"))
        _GS_LOCAL = Path(os.environ.get("GLIMMER_SERVING_DIR", HERE.parent / "r2-serving")) / "glimmer_serving.py"
    else:
        _HALO_LOCAL, _GS_LOCAL = Path(HALO_DIR), Path(APP_DIR) / "glimmer_serving.py"

    app = modal.App("inek3-geneval")
    volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

    image = (
        modal.Image.from_registry(HALO_VLLM_IMAGE)
        .entrypoint([])  # drop the NGC entrypoint script (modal.md:356-358)
        # Modal's own client inside the image, or Modal's startup fails on grpclib (modal.md:323-339).
        .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
        .run_commands(f"python3 -m pip install --no-cache-dir --target {HARNESS_SITE} "
                      + " ".join(shlex.quote(p) for p in HARNESS_PINS))
        # No PYTHONPATH here: the image's own must stay, so Halo's vLLM patches load (modal.md:337-339).
        .env({"VLLM_SERVER_DEV_MODE": "0", "HF_HOME": HF_HOME, "HF_DATASETS_CACHE": f"{HF_HOME}/datasets",
              "NLTK_DATA": f"{HF_HOME}/nltk", "GLIMMER_SERVING_DIR": APP_DIR, "PYTHONUNBUFFERED": "1"})
        # add_local_* last: they mount at container start (copy=False), and no build step may follow them
        # (modal 1.6.4 _image.py:675-692).
        .add_local_dir(HERE / "geneval", f"{APP_DIR}/geneval", ignore=["**/__pycache__", "**/*.pyc"])
        .add_local_file(_GS_LOCAL, f"{APP_DIR}/glimmer_serving.py")
        .add_local_file(_HALO_LOCAL / TEMPLATE_REL, f"{HALO_DIR}/{TEMPLATE_REL}")
    )

    def _committer(stop: threading.Event, every_s: int = 600):
        while not stop.wait(every_s):
            try:
                volume.commit()
            except Exception as e:  # a failed periodic commit must not kill the run; the final one is checked
                print(f"[runner] periodic commit failed: {e!r}", flush=True)

    @app.function(image=image, gpu="B200", volumes={MOUNT: volume}, timeout=24 * 3600, cpu=8, memory=65536)
    def geneval_job(lora: str, run_id: str, tier: str = "quick", efforts: str = "default,low",
                    noise_floor: bool = False, benches: str = "", limit: int = 0, seeds: int = 3,
                    max_num_seqs: int = 256, extra_vllm_args: str = "", reuse_base_from: str = "") -> dict:
        sys.path.insert(0, APP_DIR)
        from geneval.serving import geneval_serve_argv  # stdlib-only import chain (glimmer_serving)

        for sub in ("hf", "hf/datasets", "hf/nltk", "geneval"):
            Path(MOUNT, sub).mkdir(parents=True, exist_ok=True)
        if lora.startswith("/") and not Path(lora, "adapter_config.json").exists():
            raise FileNotFoundError(f"no adapter_config.json under {lora} on the Volume")
        out_dir = f"{RESULTS_ROOT}/{run_id}"
        copied = guard_run_dir(out_dir, lora, f"{RESULTS_ROOT}/{reuse_base_from}" if reuse_base_from else None)
        if copied:
            print(f"[runner] reused base results from {reuse_base_from}: {copied}", flush=True)
        argv = geneval_serve_argv(HALO_DIR, lora, port=PORT, max_num_seqs=max_num_seqs,
                                  extra=["--host", "127.0.0.1", *shlex.split(extra_vllm_args)])
        Path(out_dir, "serve_argv.json").write_text(json.dumps(argv, indent=1))
        subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], check=False)
        print("[runner] " + shlex.join(argv), flush=True)
        t0 = time.time()
        proc = subprocess.Popen(argv, env={**os.environ, "VLLM_SERVER_DEV_MODE": "0"})
        stop = threading.Event()
        threading.Thread(target=_committer, args=(stop,), daemon=True).start()
        try:
            waited = wait_for_server(SERVER_URL, proc)
            served = check_models(SERVER_URL)
            print(f"[runner] vLLM up after {waited:.0f} s, serving {served}", flush=True)
            log = run_all(SERVER_URL, out_dir, efforts.split(","), tier, seeds=seeds, noise_floor=noise_floor,
                          benches=[b for b in benches.split(",") if b], limit=limit or None,
                          python="python3", env=harness_env(), on_stage=lambda s: volume.commit())
            log["startup_s"] = round(waited, 1)
            log["total_s"] = round(time.time() - t0, 1)
            Path(out_dir, "runner.json").write_text(json.dumps(log, indent=2))
            return log
        finally:
            stop.set()
            proc.terminate()
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()
            volume.commit()
            print(f"[runner] results in Volume halo-runs at /geneval/{run_id} "
                  f"(modal volume get halo-runs /geneval/{run_id} ./geneval-{run_id})", flush=True)

    @app.function(image=image, gpu="B200", volumes={MOUNT: volume}, timeout=6 * 3600, cpu=8, memory=65536)
    def replay_job(run_id: str, n: int, mix: str = "", efforts: str = "", max_length: int = 4608,
                   extra_args: str = "") -> str:
        """NOT RUN ON MODAL: do a 1-minute smoke first (`--n 20`). Self-replay general mix: base Glimmer only (no adapter)
        answers train-split prompts; rows land in
        /mnt/halo/replay/<run_id>/ in the Halo SFT format (geneval/replay.py). Launch:
            modal run modal_geneval.py::replay --run-id mix1 --n 3600 [--max-length 8192]"""
        sys.path.insert(0, APP_DIR)
        from geneval.serving import geneval_serve_argv

        for sub in ("hf", "hf/datasets", "hf/nltk", "replay"):  # same cache layout as geneval_job
            Path(MOUNT, sub).mkdir(parents=True, exist_ok=True)
        out_dir = f"{MOUNT}/replay/{run_id}"
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        argv = geneval_serve_argv(HALO_DIR, None, port=PORT, extra=["--host", "127.0.0.1"])
        proc = subprocess.Popen(argv, env={**os.environ, "VLLM_SERVER_DEV_MODE": "0"})
        stop = threading.Event()
        threading.Thread(target=_committer, args=(stop,), daemon=True).start()  # commit every 10 min, as geneval_job
        try:
            wait_for_server(SERVER_URL, proc)
            check_models(SERVER_URL, required=("glimmer-base",))
            cmd = ["python3", "-m", "geneval.replay", "--server", SERVER_URL, "--out", out_dir, "--n", str(n),
                   "--max-length", str(max_length), *(["--mix", mix] if mix else []),
                   *(["--efforts", efforts] if efforts else []), *shlex.split(extra_args)]
            print("[replay] " + shlex.join(cmd), flush=True)
            subprocess.run(cmd, env=harness_env(), check=True)
            return out_dir
        finally:
            stop.set()
            proc.terminate()
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()
            volume.commit()

    @app.local_entrypoint()
    def replay(run_id: str, n: int, mix: str = "", efforts: str = "", max_length: int = 4608, gpu: str = "B200",
               extra_args: str = ""):
        print(replay_job.with_options(gpu=gpu).remote(run_id, n, mix, efforts, max_length, extra_args))

    @app.local_entrypoint()
    def main(lora: str, tier: str = "quick", efforts: str = "default,low", noise_floor: bool = False,
             benches: str = "", run_id: str = "", gpu: str = "B200", limit: int = 0, seeds: int = 3,
             max_num_seqs: int = 256, hf_secret: str = "", extra_vllm_args: str = "", reuse_base_from: str = ""):
        for e in efforts.split(","):
            leg_args(e)  # fail before any GPU starts
        run_id = run_id or time.strftime("%Y%m%d-%H%M%S") + f"-{tier}"
        print(format_estimate(estimate(tier, efforts.split(","), seeds=seeds, noise_floor=noise_floor,
                                       benches=[b for b in benches.split(",") if b] or None)))
        opts = {"gpu": gpu}
        if hf_secret:  # optional: Glimmer is not gated (agent-docs/models/muse-glimmer.md:3); a private adapter is
            opts["secrets"] = [modal.Secret.from_name(hf_secret, required_keys=["HF_TOKEN"])]
        log = geneval_job.with_options(**opts).remote(lora, run_id, tier, efforts, noise_floor, benches, limit, seeds,
                                                      max_num_seqs, extra_vllm_args, reuse_base_from)
        print(json.dumps({k: v for k, v in log.items() if k != "stages"}, indent=1))
        for s in log["stages"]:
            print(f"  {s['stage']}: rc {s['rc']}, {s['wall_s']} s")
        print(f"modal volume get halo-runs /geneval/{run_id} ./geneval-{run_id}")


def _cli(argv=None):
    """Local, no Modal: `python modal_geneval.py estimate --tier full --efforts default,low [--probe DIR]`."""
    ap = argparse.ArgumentParser(description=_cli.__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("estimate")
    e.add_argument("--tier", default="quick")
    e.add_argument("--efforts", default="default,low")
    e.add_argument("--seeds", type=int, default=3)
    e.add_argument("--noise-floor", action="store_true")
    e.add_argument("--probe", type=Path, default=None)
    e.add_argument("--startup", default="warm", choices=sorted(STARTUP_S))
    e.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    est = estimate(a.tier, a.efforts.split(","), seeds=a.seeds, noise_floor=a.noise_floor, probe_dir=a.probe,
                   startup=a.startup)
    print(json.dumps(est, indent=1, default=float) if a.json else format_estimate(est))


if __name__ == "__main__":
    _cli()
