"""General-ability check on Modal in ONE command: one GPU container serves base Glimmer + the ECG LoRA with vLLM on
localhost and runs geneval against it, then compare and the pre-registered decision.

    cd research/deep/r2-geneval
    modal run modal_geneval.py::main --lora /mnt/halo/checkpoints/ecg-pilot-lora/checkpoint-100 --tier quick
    modal run modal_geneval.py::main --lora <hf-user>/<adapter> --tier full --efforts default,low --noise-floor
    modal volume get halo-runs /geneval/<run-id> ./geneval-results          # copy the results down

r3 (agent R, 2026-12-08, local copy research/deep/r3/rerun/geneval-v3; not pushed, not run on Modal): Alp's launch
fixes checked (python symlink, --break-system-packages and the CPU `smoke` function taken; the floating image tag NOT
taken, see HALO_VLLM_IMAGE); paths found from any copy (geneval/_paths.py); new options --limit-seed, --scales,
--force-prefix, --runaway-cap, --raw-on-runaway; heartbeat.json written with every periodic commit. Tests:
tests/test_modal_runner.py and tests/test_r3.py.
Launch so a closed laptop or an agent's shell timeout cannot matter: `modal run --detach ...` (as Alp did). For the
cause of the 2026-12-08 cancellation, see research/deep/r3-rerun.md.
The r2 probe advice stands: first run `--tier quick --limit 20` (stratified since r3).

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
# r3, Alp's launch fix 1 checked and NOT taken: Alp switched to the floating tag ":vllm-0.32.0" ("the tag our ECG
# predict ran on", inek3/modal/ecg_pipeline.py:29). Both tags resolved to the same manifest on 2026-12-08 (public ECR,
# anonymous HEAD: sha256:d52223b873a9e58f281591b1fb1f149d8fd5a75da2ed44ddb6cf18c729f930db), so the probe ran the same
# bits. But ":vllm-0.32.0" tracks the latest Halo release (human-docs/installation.md:70-71; a ":vllm-0.32.0-1.2.0"
# tag exists, so it has moved before) and the jury rerun must be reproducible: keep the release pin (CONTRACT item 1,
# human-docs/modal.md:321). HALO_VLLM_DIGEST is what both tags meant on 2026-12-08; launch with GENEVAL_IMAGE_DIGEST=1
# (or =sha256:...) in the environment to pull tag@digest (unverified on Modal: from_registry with a digest reference).
HALO_VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"  # CONTRACT item 1; human-docs/modal.md:321
HALO_VLLM_DIGEST = "sha256:d52223b873a9e58f281591b1fb1f149d8fd5a75da2ed44ddb6cf18c729f930db"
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

PYTHON_SYMLINK_CMD = 'command -v python >/dev/null 2>&1 || ln -s "$(command -v python3)" /usr/local/bin/python'
PIP_FLAGS = "--break-system-packages"


def image_ref(digest: str = "") -> str:
    """The image to pull: the release tag, or tag@digest when a digest is given (GENEVAL_IMAGE_DIGEST=1 means
    HALO_VLLM_DIGEST)."""
    if not digest:
        return HALO_VLLM_IMAGE
    d = HALO_VLLM_DIGEST if digest == "1" else digest
    if not d.startswith("sha256:") or len(d) != 71:
        raise ValueError(f"bad image digest {d!r}")
    return f"{HALO_VLLM_IMAGE}@{d}"


# ---- effort legs --------------------------------------------------------------------------------------------------
LEVELS = ("low", "medium", "high", "xhigh")


def leg_args(effort: str) -> list[str]:
    """geneval.run flags for one effort leg."""
    if effort == "default":
        return ["--jury-default"]
    if effort in LEVELS:
        return ["--effort", effort]
    raise ValueError(f"unknown effort leg {effort!r}; use default or one of {LEVELS}")


FORCE_MODES = ("none", "self", "user", "user_direct", "route")  # geneval.forced.MODES (kept here: no import chain)


def leg_suffix(effort: str, force_prefix: str = "none") -> str:
    """Results-folder suffix of a leg: "_default", or "_default_fself" for a forced-prefix run, so forced rows can
    never mix with the chat rows that geneval.decision judges."""
    return f"_{effort}" + ("" if force_prefix in ("", "none") else f"_f{force_prefix}")


def harness_commands(server_url: str, out_dir: str, efforts: list[str], tier: str, *, seeds: int = 3,
                     noise_floor: bool = False, benches: list[str] | None = None, limit: int | None = None,
                     concurrency: int = 256, python: str = sys.executable, limit_seed: int = 0,
                     extra_models: list[str] | None = None, force_prefix: str = "none", runaway_cap: int = 0,
                     raw_on_runaway: bool = False, ids_from: str = "") -> list[tuple[str, list[str]]]:
    """The (stage name, argv) list the container runs, in order. Pure, so tests can check it.
    r3: --limit-seed reaches every run (base, LoRA, noise floor: same items); extra_models (served names of scaled
    or other adapters) run beside base,lora and get a compare stage each; a forced-prefix run writes to its own
    tags, compares base vs lora on them (not for route) and runs no decision (the rule judges the chat path only)."""
    if force_prefix not in FORCE_MODES:
        raise ValueError(f"force_prefix {force_prefix!r} not in {FORCE_MODES}")
    common = ["--tier", tier, "--server", server_url, "--out", out_dir, "--concurrency", str(concurrency)]
    for b in benches or []:
        common += ["--bench", b]
    if ids_from:
        common += ["--ids-from", ids_from]
    elif limit:
        common += ["--limit", str(limit), "--limit-seed", str(limit_seed)]
    if force_prefix != "none":
        common += ["--force-prefix", force_prefix]
    if runaway_cap:
        common += ["--runaway-cap", str(runaway_cap)]
    if raw_on_runaway:
        common += ["--raw-on-runaway"]
    models = ["base", "lora", *(extra_models or [])]
    mod = [python, "-m"]
    cmds: list[tuple[str, list[str]]] = []
    for e in efforts:
        leg, sfx = leg_args(e), leg_suffix(e, force_prefix)
        cmds.append((f"run {','.join(models)} {e}", mod + ["geneval.run", "--model", ",".join(models),
                                                           "--seeds", str(seeds), *leg, "--tag-suffix", sfx,
                                                           *common]))
        if noise_floor:  # base again with seeds 3..5: the base-vs-base noise floor at the same leg
            cmds.append((f"run noise floor {e}", mod + ["geneval.run", "--model", "base", "--seeds", str(seeds),
                                                       "--seed-offset", str(seeds), "--tag", f"base_s3{sfx}",
                                                       *leg, *common]))
    if force_prefix == "route":
        return cmds  # probabilities only: nothing to compare or decide
    for e in efforts:
        sfx = leg_suffix(e, force_prefix)
        for m in ["lora", *(extra_models or [])]:
            cmds.append((f"compare {e}" if m == "lora" else f"compare {m} {e}", mod + ["geneval.compare", "--results", out_dir, "--a", f"base{sfx}",
                                                    "--b", f"{m}{sfx}"]))
        if noise_floor:
            cmds.append((f"compare noise floor {e}", mod + ["geneval.compare", "--results", out_dir,
                                                            "--a", f"base{sfx}", "--b", f"base_s3{sfx}"]))
    if force_prefix == "none":
        cmds.append(("decision", mod + ["geneval.decision", "--results", out_dir, "--efforts", ",".join(efforts)]
                     + (["--noise"] if noise_floor else [])))
    return cmds


# ---- several adapters on one server (r3, agent F's request 3) ------------------------------------------------------
def scaled_names(scales: list[float]) -> list[tuple[str, str]]:
    """(served name, folder name) per scale: 0.5 -> ("ecg-lora-s050", "s050")."""
    out = []
    for x in scales:
        if not 0 < x <= 1.5:
            raise ValueError(f"scale {x} outside (0, 1.5]")
        tag = f"s{round(x * 100):03d}"
        out.append((f"{SERVED[1]}-{tag}", tag))
    return out


def with_extra_loras(argv: list[str], extra: list[tuple[str, str]]) -> list[str]:
    """Add (name, path) adapters to a serve line that already serves one LoRA: more `name=path` values after the one
    --lora-modules flag, and --max-loras raised to the number of adapters (all may share one batch)."""
    if not extra:
        return list(argv)
    argv = list(argv)
    i = argv.index("--lora-modules")
    j = i + 1
    while j < len(argv) and not argv[j].startswith("--"):
        j += 1
    argv[j:j] = [f"{n}={p}" for n, p in extra]
    k = argv.index("--max-loras")
    argv[k + 1] = str(1 + len(extra) + (j - i - 2))
    return argv


def progress_snapshot(out_dir: str, stage: str = "", now=time.time) -> dict:
    """r3: what the periodic Volume commit also writes (heartbeat.json): rows per results file, the newest row's
    completion time and the stage. A run that is stopped from outside leaves this behind (the 2026-12-08 probe left
    rows only, so when and where it stopped had to be inferred)."""
    rows, newest = {}, 0.0
    for f in sorted(Path(out_dir).glob("*/*.jsonl")):
        n = 0
        with f.open() as fh:
            for line in fh:
                n += 1
                try:
                    newest = max(newest, float(json.loads(line).get("t_done") or 0))
                except (json.JSONDecodeError, ValueError, TypeError):
                    pass
        rows[f"{f.parent.name}/{f.name}"] = n
    return {"time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now())), "stage": stage, "rows": rows,
            "newest_row_t_done": newest or None}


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


SELECTION_KEYS = ("tier", "limit", "limit_seed", "ids_from", "runaway_cap", "force_prefix", "selection")


def selection_config(tier: str, limit: int | None, limit_seed: int = 0, runaway_cap: int = 0,
                     force_prefix: str = "none", ids_from: str = "") -> dict:
    """r3: what decides WHICH rows a results folder holds and how they were capped. Base rows may only be reused
    between folders whose selection_config is equal (r2's --limit picked other items; a cap changes base scores)."""
    if ids_from:
        limit, limit_seed = None, 0
    return {"tier": tier, "limit": limit or None, "limit_seed": limit_seed if limit else None,
            "ids_from": ids_from or None,
            "runaway_cap": runaway_cap or None, "force_prefix": force_prefix, "selection": "r3"}


def guard_run_dir(out_dir: str, lora: str, reuse_base_from: str | None = None, config: dict | None = None) -> list[str]:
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
        if config is not None:  # r3: never pair base rows chosen or capped differently
            f = src / "run_config.json"
            theirs = json.loads(f.read_text()) if f.exists() else {"selection": "r2"}
            diff = {k: (theirs.get(k), config.get(k)) for k in SELECTION_KEYS if theirs.get(k) != config.get(k)}
            if diff:
                raise RuntimeError(f"--reuse-base-from {reuse_base_from}: selection differs {diff}; run base again")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    marker = out / "adapter.txt"
    if marker.exists() and marker.read_text().strip() != lora:
        raise RuntimeError(f"{out_dir} holds results for adapter {marker.read_text().strip()!r}, not {lora!r}; "
                           "use a new --run-id")
    marker.write_text(lora + "\n")
    if config is not None:
        cf = out / "run_config.json"
        if cf.exists() and json.loads(cf.read_text()) != config:
            raise RuntimeError(f"{out_dir} was run with {cf.read_text()}, not {config}; use a new --run-id")
        cf.write_text(json.dumps(config, indent=1))
    copied = []
    for d in sources:
        if not (out / d.name).exists():
            shutil.copytree(d, out / d.name)
            copied.append(d.name)
    return copied


def run_all(server_url: str, out_dir: str, efforts: list[str], tier: str, *, seeds: int = 3,
            noise_floor: bool = False, benches: list[str] | None = None, limit: int | None = None,
            concurrency: int = 256, python: str = sys.executable, env: dict | None = None, cwd: str | None = None,
            on_stage=None, require_decision: bool = True, on_start=None, **opts) -> dict:
    """Everything after the server is up: run, compare, decision. Writes <out_dir>/runner.json with per-stage wall
    times and return codes. A failing run stage stops the job (raise); geneval.run resumes on relaunch.
    If geneval.decision is missing (ImportError/No module), ``require_decision=False`` records it and carries on."""
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    log = {"server_url": server_url, "efforts": efforts, "tier": tier, "seeds": seeds, "noise_floor": noise_floor,
           "benches": benches, "limit": limit, **opts, "stages": []}
    for name, argv in harness_commands(server_url, out_dir, efforts, tier, seeds=seeds, noise_floor=noise_floor,
                                       benches=benches, limit=limit, concurrency=concurrency, python=python, **opts):
        print(f"[runner] {name}: {shlex.join(argv)}", flush=True)
        if on_start:
            on_start(name)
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
        # r3: resolved by geneval/_paths.py ($HALO_DIR / $GLIMMER_SERVING_DIR first, then the nearest ancestor),
        # so the runner launches from any copy (r2 hard-coded parents[2]; Alp set both variables by hand).
        sys.path.insert(0, str(HERE))
        from geneval._paths import halo_dir as _hd, serving_dir as _sd

        _h, _s = _hd(HERE), _sd(HERE)
        if _h is None or _s is None:
            raise FileNotFoundError(f"set HALO_DIR (found {_h}) and GLIMMER_SERVING_DIR (found {_s}) before modal run")
        _HALO_LOCAL, _GS_LOCAL = _h, _s / "glimmer_serving.py"
    else:
        _HALO_LOCAL, _GS_LOCAL = Path(HALO_DIR), Path(APP_DIR) / "glimmer_serving.py"

    app = modal.App("inek3-geneval")
    volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

    image = (
        modal.Image.from_registry(image_ref(os.environ.get("GENEVAL_IMAGE_DIGEST", "")))
        .entrypoint([])  # drop the NGC entrypoint script (modal.md:356-358)
        # r3, Alp's launch fixes 2-3 (runner-launch-fixes.patch), taken: the image has python3 but no `python`, and
        # its system pip refuses to install without --break-system-packages (PEP 668). The symlink only acts when
        # `python` is missing. The flag is required on the system install (Modal client) and harmless on --target.
        .run_commands(PYTHON_SYMLINK_CMD)
        # Modal's own client inside the image, or Modal's startup fails on grpclib (modal.md:323-339).
        .run_commands(f"python3 -m pip install --no-cache-dir {PIP_FLAGS} 'modal=={modal.__version__}'")
        .run_commands(f"python3 -m pip install --no-cache-dir {PIP_FLAGS} --target {HARNESS_SITE} "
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

    _STAGE = {"name": "startup", "out_dir": ""}

    def _committer(stop: threading.Event, every_s: int = 600):
        while not stop.wait(every_s):
            try:
                if _STAGE["out_dir"]:  # r3: leave a timeline behind (see progress_snapshot)
                    Path(_STAGE["out_dir"], "heartbeat.json").write_text(
                        json.dumps(progress_snapshot(_STAGE["out_dir"], _STAGE["name"]), indent=1))
                volume.commit()
            except Exception as e:  # a failed periodic commit must not kill the run; the final one is checked
                print(f"[runner] periodic commit failed: {e!r}", flush=True)

    @app.function(image=image, gpu="B200", volumes={MOUNT: volume}, timeout=24 * 3600, cpu=8, memory=65536)
    def geneval_job(lora: str, run_id: str, tier: str = "quick", efforts: str = "default,low",
                    noise_floor: bool = False, benches: str = "", limit: int = 0, seeds: int = 3,
                    max_num_seqs: int = 256, extra_vllm_args: str = "", reuse_base_from: str = "",
                    limit_seed: int = 0, scales: str = "", force_prefix: str = "none", runaway_cap: int = 0,
                    raw_on_runaway: bool = False, ids_from: str = "") -> dict:
        sys.path.insert(0, APP_DIR)
        from geneval.serving import geneval_serve_argv  # stdlib-only import chain (glimmer_serving)

        for sub in ("hf", "hf/datasets", "hf/nltk", "geneval"):
            Path(MOUNT, sub).mkdir(parents=True, exist_ok=True)
        if lora.startswith("/") and not Path(lora, "adapter_config.json").exists():
            raise FileNotFoundError(f"no adapter_config.json under {lora} on the Volume")
        out_dir = f"{RESULTS_ROOT}/{run_id}"
        copied = guard_run_dir(out_dir, lora, f"{RESULTS_ROOT}/{reuse_base_from}" if reuse_base_from else None,
                               config=selection_config(tier, limit or None, limit_seed, runaway_cap, force_prefix,
                                                       ids_from))
        if copied:
            print(f"[runner] reused base results from {reuse_base_from}: {copied}", flush=True)
        argv = geneval_serve_argv(HALO_DIR, lora, port=PORT, max_num_seqs=max_num_seqs,
                                  extra=["--host", "127.0.0.1", *shlex.split(extra_vllm_args)])
        # r3: scaled copies of the adapter served beside it (geneval.scale_adapter; lora_alpha x s)
        extra = []
        if scales:
            from geneval.scale_adapter import scale_adapter

            src = Path(lora) if lora.startswith("/") else None
            if src is None:
                raise ValueError("--scales needs the adapter on the Volume (an absolute /mnt/halo path)")
            for (name, tag), x in zip(scaled_names([float(v) for v in scales.split(",")]), scales.split(",")):
                dst = Path(out_dir, "adapters", tag)
                if not dst.exists():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    scale_adapter(src, dst, float(x))
                extra.append((name, str(dst)))
            argv = with_extra_loras(argv, extra)
        Path(out_dir, "serve_argv.json").write_text(json.dumps(argv, indent=1))
        _STAGE["out_dir"] = out_dir
        subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], check=False)
        print("[runner] " + shlex.join(argv), flush=True)
        t0 = time.time()
        proc = subprocess.Popen(argv, env={**os.environ, "VLLM_SERVER_DEV_MODE": "0"})
        stop = threading.Event()
        threading.Thread(target=_committer, args=(stop,), daemon=True).start()
        try:
            waited = wait_for_server(SERVER_URL, proc)
            served = check_models(SERVER_URL, required=(*SERVED, *(n for n, _ in extra)))
            print(f"[runner] vLLM up after {waited:.0f} s, serving {served}", flush=True)
            log = run_all(SERVER_URL, out_dir, efforts.split(","), tier, seeds=seeds, noise_floor=noise_floor,
                          benches=[b for b in benches.split(",") if b], limit=limit or None,
                          python="python3", env=harness_env(), on_stage=lambda s: volume.commit(),
                          on_start=lambda n: _STAGE.update(name=n), limit_seed=limit_seed,
                          extra_models=[n for n, _ in extra], force_prefix=force_prefix, runaway_cap=runaway_cap,
                          raw_on_runaway=raw_on_runaway, ids_from=ids_from)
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
             max_num_seqs: int = 256, hf_secret: str = "", extra_vllm_args: str = "", reuse_base_from: str = "",
             limit_seed: int = 0, scales: str = "", force_prefix: str = "none", runaway_cap: int = 0,
             raw_on_runaway: bool = False, ids_from: str = ""):
        for e in efforts.split(","):
            leg_args(e)  # fail before any GPU starts
        harness_commands("x", "x", efforts.split(","), tier, force_prefix=force_prefix)  # validates force_prefix
        if scales:
            scaled_names([float(v) for v in scales.split(",")])
        run_id = run_id or time.strftime("%Y%m%d-%H%M%S") + f"-{tier}"
        print(format_estimate(estimate(tier, efforts.split(","), seeds=seeds, noise_floor=noise_floor,
                                       benches=[b for b in benches.split(",") if b] or None)))
        opts = {"gpu": gpu}
        if hf_secret:  # optional: Glimmer is not gated (agent-docs/models/muse-glimmer.md:3); a private adapter is
            opts["secrets"] = [modal.Secret.from_name(hf_secret, required_keys=["HF_TOKEN"])]
        log = geneval_job.with_options(**opts).remote(lora, run_id, tier, efforts, noise_floor, benches, limit, seeds,
                                                      max_num_seqs, extra_vllm_args, reuse_base_from, limit_seed,
                                                      scales, force_prefix, runaway_cap, raw_on_runaway,
                                                      ids_from)
        print(json.dumps({k: v for k, v in log.items() if k != "stages"}, indent=1))
        for s in log["stages"]:
            print(f"  {s['stage']}: rc {s['rc']}, {s['wall_s']} s")
        print(f"modal volume get halo-runs /geneval/{run_id} ./geneval-{run_id}")


if modal is not None:
    @app.function(image=image, cpu=2, memory=8192, timeout=900)
    def smoke() -> None:
        """r3, Alp's launch fix 4 (taken as is): a CPU-only check of the image before any GPU run: python, the
        Modal client, the harness packages, the template, vLLM. `modal run modal_geneval.py::smoke` (cents)."""
        script = (
            "set -x; which python python3 vllm; python --version; "
            "python3 -c 'import modal, grpclib; print(\"modal\", modal.__version__)'; "
            f"PYTHONPATH={HARNESS_SITE}:{APP_DIR} GLIMMER_SERVING_DIR={APP_DIR} python3 -c "
            "'import datasets, httpx, pyarrow, math_verify, nltk, langdetect; import geneval.serving, geneval.run, "
            "geneval.decision, geneval.compare, geneval.forced; print(\"harness ok\")'; "
            f"ls {HALO_DIR}/jinja-templates/muse-glimmer/; python3 -c 'import vllm; print(\"vllm\", vllm.__version__)'"
        )
        subprocess.run(["bash", "-c", script], check=False)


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
