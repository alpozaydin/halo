"""ECG pipeline on Modal: fetch PTB-XL, build dataset splits on CPU, train on one B200.

Everything lives on the Volume "halo-runs" at /mnt/halo, so image paths written by ``build`` stay valid in ``train``.
Run from the repo root:
    modal run inek3/modal/ecg_pipeline.py::fetch
    modal run inek3/modal/ecg_pipeline.py::build --name pilot --split train --extra '--limit 2000 --photo-share 0.5'
    modal run inek3/modal/ecg_pipeline.py::build --name pilot --split val --extra '--limit 500 --variants clean,photo'
    modal run inek3/modal/ecg_pipeline.py::train --config inek3/ecg/configs/pilot-lora.yaml
    modal run inek3/modal/ecg_pipeline.py::merge_adapter --adapter-dir <checkpoint dir> --output-dir <merged dir>
    modal run inek3/modal/ecg_pipeline.py::predict --rows <split jsonl> --out-dir <dir> --model tuned --model-path <merged dir>
    modal run inek3/modal/ecg_pipeline.py::run_eval_lora --rows <eval jsonl> --out-dir <dir> --adapter <checkpoint dir>
Halo refuses a vLLM adapter export for this dense model (adapter decode measured over 5% slower than merged
weights), so a trained adapter is merged on CPU and the merged checkpoint is served.
The build image clones ecg-image-kit (BSD-3) at a pinned commit, so nothing large is uploaded from the laptop.
"""

import hashlib
import json
import logging
import math
import os
import shlex
import struct
import subprocess
import time
import urllib.request
from pathlib import Path

import modal

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(message)s")

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
# Pinned to the release tag (r4-win, measured 9 Dec): the floating "vllm-0.32.0" tag moved to the Halo 1.3.1 build
# (sha256:6494286c...); the stored pilot/R/M predictions ran on the 1.3.0 build. Expected digest of this tag:
# sha256:d52223b873a9e58f281591b1fb1f149d8fd5a75da2ed44ddb6cf18c729f930db (a tag@digest reference is untested on Modal).
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
GLIMMER = "meta-models/Muse-Glimmer-30B"
GLIMMER_REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"
TEMPLATE = "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"
# ECG serving template: Halo's plus the optional answer_route kwarg; byte-identical render when the kwarg is unset.
# serve_image ships inek3/ to /repo/inek3, so it is in the container without another add_local_file.
ECG_ROUTE_TEMPLATE = "inek3/ecg/muse-glimmer-ecg-route.jinja"
SERVER_START_TIMEOUT_S = 900
# Inside the container Modal imports this file from /root, where parents[2] does not exist.
REPO_ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/repo")
KIT_REPO = "https://github.com/alphanumericslab/ecg-image-kit.git"
KIT_COMMIT = "27b90f56896c9fc78b05a83ca14844ea2637aa0b"
MOUNT = Path("/mnt/halo")
PTBXL_URL = "https://physionet.org/static/published-projects/ptb-xl/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3.zip"
PTBXL_PLUS_URL = "https://physionet.org/files/ptb-xl-plus/1.0.1/features/"
PTBXL_PLUS_FILES = ("12sl_features.csv", "feature_description.csv")
# The 12SL statements for build_dataset --twelve-sl (rate-consistent rhythm labels); sha256 1199e5cf…0199 in the
# release's SHA256SUMS.txt.
PTBXL_PLUS_STATEMENTS_URL = "https://physionet.org/files/ptb-xl-plus/1.0.1/labels/12sl_statements.csv"
PTBXL_DIR = MOUNT / "ecg" / "raw" / "ptb-xl-1.0.3"
BUILD_CPUS = 32
B200_USD_PER_HOUR = 7.49  # Modal's list price on Dec 8, 2026; the cost line in the training log uses it
MULTI_GPUS = 4  # ranks of train_multi; with gradient_accumulation_steps 4 the effective batch stays 16 rows

app = modal.App("inek3-ecg")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
HUB_EXPORT_DIR = MOUNT / "hub-export"
# The launching shell's HF_TOKEN, when it has one, as this app's ephemeral secret; the training functions take it
# too, so a recipe can read a dataset repo that is still private. The list always holds ONE secret (an empty one
# without a token, and in the container): Modal compares a function's dependencies between the launching process
# and the container, and a list that is empty on one side only fails at start-up.
_HF_SECRETS = [modal.Secret.from_dict(
    {"HF_TOKEN": os.environ["HF_TOKEN"]} if modal.is_local() and os.environ.get("HF_TOKEN") else {}
)]

build_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("unzip", "curl", "git", "libgl1", "libglib2.0-0")  # imgaug pulls the non-headless OpenCV
    .pip_install(
        "imageio==2.27.0", "imgaug==0.4.0", "imutils==0.5.4", "matplotlib==3.11.2", "numpy==1.26.4",
        "opencv-python-headless==4.6.0.66", "pandas==2.2.2", "pillow==10.3.0", "pyyaml==6.0.4", "qrcode==7.4.2",
        "requests==2.34.2", "scikit-image==0.21.0", "scipy==1.17.1", "shapely==2.2.0", "wfdb==4.1.2",
    )
    .env({"PYTHONPATH": "/repo"})
    .run_commands(
        f"git clone --quiet {KIT_REPO} /kit && git -C /kit checkout --quiet {KIT_COMMIT}"
        " && rm -rf /kit/.git /kit/codes/ecg-image-generator/SampleData"
    )
    .add_local_dir(REPO_ROOT / "inek3", remote_path="/repo/inek3", ignore=["**/__pycache__"])
)

train_image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/repo",
            "HALO_IN_CONTAINER": "1",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "HALO_DATA_ROOT": "/mnt/halo",
        }
    )
    .add_local_dir(REPO_ROOT, remote_path="/repo", ignore=[".git", "tests", "agent-docs", "human-docs", "**/__pycache__"])
)


serve_image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])
    # Upstream vLLM ships python3 only, and Modal needs `python`. PYTHONPATH stays the image's own (it holds Halo's
    # vLLM patches); `python -m` from /repo finds our package.
    .run_commands('command -v python >/dev/null 2>&1 || ln -s "$(command -v python3)" /usr/local/bin/python')
    # Modal mounts only its own package at /pkg; without its dependencies (grpclib, synchronicity) every container
    # dies at startup. Pinned to the local client's version; the install only adds packages, vLLM's stay as they are.
    .run_commands(f"python -m pip install --no-cache-dir --break-system-packages modal=={modal.__version__}")
    .env({"HF_HOME": "/mnt/halo/hf"})  # TMPDIR stays local: vLLM keeps IPC sockets there
    .add_local_file(REPO_ROOT / TEMPLATE, remote_path=f"/repo/{TEMPLATE}")
    .add_local_dir(REPO_ROOT / "inek3", remote_path="/repo/inek3", ignore=["**/__pycache__"])
)


@app.function(image=build_image, volumes={str(MOUNT): volume}, timeout=2 * 3600)
def fetch() -> None:
    """Download PTB-XL 1.0.3 (1.84 GB zip) and the PTB-XL+ 12SL feature table once; both are CC BY 4.0."""
    raw = MOUNT / "ecg" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    if not (PTBXL_DIR / "ptbxl_database.csv").exists():
        zip_path = raw / "ptb-xl-1.0.3.zip"
        subprocess.run(["curl", "-fL", "--retry", "5", "-o", str(zip_path), PTBXL_URL], check=True)
        subprocess.run(["unzip", "-q", "-o", str(zip_path), "-d", str(raw)], check=True)
        next(p for p in raw.iterdir() if p.is_dir() and p.name.startswith("ptb-xl-a-large")).rename(PTBXL_DIR)
        zip_path.unlink()
    for name in PTBXL_PLUS_FILES:
        dest = raw / "ptb-xl-plus" / name
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["curl", "-fL", "--retry", "5", "-o", str(dest), PTBXL_PLUS_URL + name], check=True)
    statements = raw / "ptb-xl-plus" / "12sl_statements.csv"
    if not statements.exists():
        subprocess.run(["curl", "-fL", "--retry", "5", "-o", str(statements), PTBXL_PLUS_STATEMENTS_URL], check=True)
    volume.commit()
    logger.info(sorted(p.name for p in PTBXL_DIR.iterdir()))


@app.function(image=build_image, volumes={str(MOUNT): volume}, cpu=BUILD_CPUS, memory=65536, timeout=6 * 3600)
def build(name: str, split: str, extra: str = "") -> None:
    """Run ``inek3.ecg.build_dataset`` into /mnt/halo/ecg/<name>; ``extra`` holds its other flags."""
    cmd = [
        "python", "-m", "inek3.ecg.build_dataset", "--ptbxl", str(PTBXL_DIR), "--kit", "/kit",
        "--out", str(MOUNT / "ecg" / name), "--split", split, "--workers", str(BUILD_CPUS), *shlex.split(extra),
    ]
    try:
        subprocess.run(cmd, cwd="/repo", check=True)
    finally:
        volume.commit()  # keep the images already rendered if the build dies


def _train(launcher: list[str], gpus: int, config: str, overrides: str, env: str, seed: int, card: str) -> None:
    """Run Halo's SFT script through ``launcher`` and log the command, the wall time and the cost of ``gpus`` B200s."""
    extra_env = dict(kv.split("=", 1) for kv in env.split(",") if kv.strip())
    seed_flags = [f"--seed={seed}", f"--data_seed={seed}"] if seed >= 0 else []
    resume = "--resume_from_checkpoint=true"
    cmd = [*launcher, "scripts/training/sft.py", config, *shlex.split(overrides), *seed_flags, resume]
    logger.info(f"[train] card: {card or 'none'}; extra env: {extra_env}; command: {shlex.join(cmd)}")
    for sub in ("hf", "hf/datasets", "checkpoints"):
        (MOUNT / sub).mkdir(parents=True, exist_ok=True)
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], check=False)
    started = time.monotonic()
    try:
        subprocess.run(cmd, cwd="/repo", check=True, env={**os.environ, **extra_env})
    finally:
        hours = (time.monotonic() - started) / 3600
        # Wall time of the training process only: container start and the image pull are billed on top.
        logger.info(
            f"[train] card: {card or 'none'}; wall time {hours * 60:.1f} min; "
            f"about ${hours * B200_USD_PER_HOUR * gpus:.2f} at ${B200_USD_PER_HOUR}/h for {gpus} B200"
        )
        volume.commit()


# Modal can preempt a GPU function and then reruns it on the same input, so the timeout covers a full-resolution
# run of 1.5 epochs (about 10.7 h) and every launch resumes.
@app.function(
    image=train_image, gpu="B200", volumes={str(MOUNT): volume}, timeout=24 * 3600, secrets=_HF_SECRETS
)
def train(config: str, overrides: str = "", env: str = "", seed: int = -1, card: str = "") -> None:
    """Run Halo's SFT script on ``config`` (a repo-relative YAML) with optional ``--key=value`` overrides and
    ``KEY=VALUE`` environment variables, comma separated (e.g. ``HALO_MASK_TURN_START_ROUTE=76976``).

    ``seed`` (0 or more) sets both ``seed`` and ``data_seed``; ``card`` is the run's result card id, printed in the
    log. Every launch passes ``resume_from_checkpoint=true``: Halo resumes from the newest complete checkpoint in
    ``output_dir`` and starts fresh when there is none, so a new run needs a new ``output_dir``."""
    _train(["python"], 1, config, overrides, env, seed, card)


# Without a CPU request Modal throttles a container at 16.125 cores (request 0.125 + 16). Four ranks, each with its
# dataloader workers and the dataset maps, then starve: the first four-GPU dry run prepared its rows six times
# slower than one GPU and missed Modal's heartbeat for four minutes. 24 cores (limit 40) and 128 GiB are reserved.
@app.function(
    image=train_image, gpu=f"B200:{MULTI_GPUS}", cpu=24.0, memory=131072, volumes={str(MOUNT): volume},
    timeout=24 * 3600, secrets=_HF_SECRETS,
)
def train_multi(config: str, overrides: str = "", env: str = "", seed: int = -1, card: str = "") -> None:
    """``train`` on ``MULTI_GPUS`` B200s of one node: Halo's data-parallel path, ``torchrun`` on FSDP2.

    The effective batch is rows per device x accumulation x ranks, so pass ``--gradient_accumulation_steps=4`` to
    keep the 16 rows of the one-GPU configs. A checkpoint written here holds one optimizer shard per rank: it
    resumes under ``train_multi`` only, and a one-GPU checkpoint does not resume here. The route-token mask reads
    its variable in every rank, which inherits ``env``.

    Two Halo options cut the per-micro-step traffic of the frozen base without changing what is computed:
    ``--fsdp_reshard_after_backward=false`` (same arithmetic) and ``--fsdp_defer_grad_sync=true`` (the same sum in
    another order, so equal to rounding)."""
    _train(["torchrun", f"--nproc_per_node={MULTI_GPUS}"], MULTI_GPUS, config, overrides, env, seed, card)


@app.function(image=train_image, volumes={str(MOUNT): volume}, cpu=2, memory=4096, timeout=600)
def adapter_keys(adapters: str) -> None:
    """Print the tensor names, shapes and dtypes of each ``adapter_model.safetensors`` under the comma-separated
    adapter folders, and whether they all match the first one. Reads only the file headers."""
    tables = {}
    for folder in (a.strip() for a in adapters.split(",") if a.strip()):
        with open(Path(folder) / "adapter_model.safetensors", "rb") as f:
            header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
        table = {k: (v["dtype"], tuple(v["shape"])) for k, v in header.items() if k != "__metadata__"}
        digest = hashlib.sha256(json.dumps(sorted(table.items())).encode()).hexdigest()[:16]
        params = sum(math.prod(shape) for _, shape in table.values())
        dtypes = sorted({dtype for dtype, _ in table.values()})
        logger.info(f"[adapter] {folder}: {len(table)} tensors, {params:,} values, dtypes {dtypes}, digest {digest}")
        tables[folder] = table
    first = next(iter(tables.values()))
    for folder, table in tables.items():
        same = table == first
        logger.info(f"[adapter] {folder}: names, shapes and dtypes {'match' if same else 'DIFFER from'} the first")
        if not same:
            diff = sorted(set(table) ^ set(first))[:5] or [k for k in table if table[k] != first[k]][:5]
            logger.info(f"[adapter]   e.g. {diff}")


@app.function(image=train_image, volumes={str(MOUNT): volume}, cpu=8, memory=32768, timeout=2 * 3600)
def merge_adapter(adapter_dir: str, output_dir: str) -> None:
    """Fold a trained LoRA adapter into the base weights shard by shard (Halo's merge_peft_adapters.py --streaming)."""
    cmd = [
        "python", "scripts/after_training/merge_peft_adapters.py", "--adapter_dir", adapter_dir,
        "--output_dir", output_dir, "--base_revision", GLIMMER_REVISION, "--streaming",
    ]
    try:
        subprocess.run(cmd, cwd="/repo", check=True)
    finally:
        volume.commit()


@app.function(image=train_image, volumes={str(MOUNT): volume}, cpu=8, memory=32768, timeout=3 * 3600)
def export_hf(name: str, ecg: str, replay: str, source_prefix: str) -> None:
    """Write the run's two JSONL files as the two Hub configs under /mnt/halo/hub-export/<name>
    (``inek3.ecg.export_hf export``); no token and no upload. Refuses a folder that already holds an export."""
    out = HUB_EXPORT_DIR / name
    cmd = [
        "python", "-m", "inek3.ecg.export_hf", "export", "--ecg", ecg, "--replay", replay, "--out", str(out),
        "--source-prefix", source_prefix, "--workers", "8",
    ]
    logger.info(f"[export_hf] {shlex.join(cmd)}")
    try:
        subprocess.run(cmd, cwd="/repo", check=True)
        logger.info((out / "manifest.json").read_text()[:1500])
    finally:
        volume.commit()


@app.function(
    image=train_image, volumes={str(MOUNT): volume}, cpu=16, memory=65536, timeout=3 * 3600, secrets=_HF_SECRETS
)
def hub_check(files: str, hub: str, test_size: float, limit: int = 0, out: str = "") -> None:
    """``inek3.ecg.hub_check``: Halo's own loader and row processor on the JSONL ``files`` and on the ``hub`` form
    (comma-separated entries, the same order), compared row by row. ``hub`` takes Hub ids (``org/name:config``; a
    private repo needs HF_TOKEN in the launching shell) or Parquet globs of an export on the Volume. The datasets
    cache stays on the container's disk, so the check leaves nothing on the Volume but ``out``."""
    cmd = [
        "python", "-m", "inek3.ecg.hub_check", "--files", *files.split(","), "--hub", *hub.split(","),
        "--test-size", str(test_size), "--workers", "16", "--limit", str(limit), *(["--out", out] if out else []),
    ]
    logger.info(f"[hub_check] {shlex.join(cmd)}")
    env = {**os.environ, "HF_DATASETS_CACHE": "/tmp/hf-datasets", "HF_HOME": "/tmp/hf-home"}
    try:
        subprocess.run(cmd, cwd="/repo", check=True, env=env)
    finally:
        if out:
            volume.commit()


@app.function(
    image=train_image, volumes={str(MOUNT): volume}, cpu=8, memory=16384, timeout=6 * 3600, secrets=_HF_SECRETS
)
def push_hf(name: str, repo: str, public: bool = False) -> None:
    """Upload /mnt/halo/hub-export/<name> to the dataset repo ``repo`` (``inek3.ecg.export_hf push``), private unless
    ``public``. HF_TOKEN comes from the launching shell; it is never written to the Volume or the log."""
    cmd = [
        "python", "-m", "inek3.ecg.export_hf", "push", "--folder", str(HUB_EXPORT_DIR / name), "--repo", repo,
        "--workers", "8", *(["--public"] if public else []),
    ]
    logger.info(f"[push_hf] {shlex.join(cmd)}")
    # HF_HOME moves off the Volume for this process, so no client cache of the upload lands there. The upload keeps
    # its resume notes in <folder>/.cache, which the push leaves out of the repo.
    subprocess.run(cmd, cwd="/repo", check=True, env={**os.environ, "HF_HOME": "/tmp/hf-home"})


@app.function(
    image=train_image, volumes={str(MOUNT): volume}, cpu=4, memory=8192, timeout=2 * 3600, secrets=_HF_SECRETS
)
def push_adapter(adapter_dir: str, repo: str, public: bool = False) -> None:
    """Upload one checkpoint's adapter files to the model repo ``repo`` (``inek3.ecg.push_adapter``): the weights,
    the config, the tokenizer and template files and the loss log, not the optimizer state. Private unless
    ``public``. HF_TOKEN comes from the launching shell."""
    cmd = [
        "python", "-m", "inek3.ecg.push_adapter", "--folder", adapter_dir, "--repo", repo,
        *(["--public"] if public else []),
    ]
    logger.info(f"[push_adapter] {shlex.join(cmd)}")
    subprocess.run(cmd, cwd="/repo", check=True, env={**os.environ, "HF_HOME": "/tmp/hf-home"})


@app.function(
    image=train_image, volumes={str(MOUNT): volume}, cpu=8, memory=16384, timeout=3 * 3600, secrets=_HF_SECRETS
)
def push_folder(folder: str, repo: str, public: bool = False) -> None:
    """Upload a rows folder of the Volume to the dataset repo ``repo`` as it is (``inek3.ecg.push_folder``): for the
    eval data, ``--folder /mnt/halo/ecg/final`` keeps ``test.jsonl``, ``test-controls.jsonl`` and ``images/`` at the
    repo's root, where ``run_eval --rows hf:<repo>@<rev>:test.jsonl`` reads them. Nothing is written into the
    folder. Private unless ``public``. HF_TOKEN comes from the launching shell."""
    cmd = [
        "python", "-m", "inek3.ecg.push_folder", "--folder", folder, "--repo", repo,
        *(["--public"] if public else []),
    ]
    logger.info(f"[push_folder] {shlex.join(cmd)}")
    subprocess.run(cmd, cwd="/repo", check=True, env={**os.environ, "HF_HOME": "/tmp/hf-home"})


def _wait_for_server(server: subprocess.Popen) -> None:
    deadline = time.monotonic() + SERVER_START_TIMEOUT_S
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"vLLM exited with code {server.returncode} before it was ready")
        try:
            with urllib.request.urlopen("http://localhost:8000/health", timeout=5) as resp:
                if resp.status == 200:
                    return
        except OSError:
            pass
        time.sleep(10)
    raise TimeoutError(f"vLLM was not ready after {SERVER_START_TIMEOUT_S} s")


@app.function(image=serve_image, gpu="B200", volumes={str(MOUNT): volume}, timeout=3 * 3600)
def predict(rows: str, out_dir: str, model: str = "base", model_path: str = "", extra: str = "") -> None:
    """Serve ``model_path`` (default: the base release) as ``model`` and run inek3.ecg.predict on ``rows`` into
    ``<out_dir>/<model>.jsonl``; ``extra`` holds predict's other flags, with ``;`` between passes on one server."""
    source = ["--revision", GLIMMER_REVISION] if not model_path else []
    cmd = [
        "vllm", "serve", model_path or GLIMMER, *source, "--served-model-name", model,
        # ECG serving template (Halo's + optional answer_route); identical render when the kwarg is unset.
        "--chat-template", f"/repo/{ECG_ROUTE_TEMPLATE}", "--max-model-len", "8192", "--limit-mm-per-prompt", '{"image": 1}',
        # Without both parsers the " to=user" recipient header and any reasoning leak into the answer text.
        "--reasoning-parser", "muse_glimmer", "--tool-call-parser", "muse_glimmer", "--port", "8000",
    ]
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    server = subprocess.Popen(cmd)
    try:
        _wait_for_server(server)
        for flags in extra.split(";"):
            subprocess.run(
                [
                    "python", "-m", "inek3.ecg.predict", "--rows", rows, "--out", f"{out_dir}/{model}.jsonl",
                    "--base-url", "http://localhost:8000/v1", "--model", model, "--workers", "32", *shlex.split(flags),
                ],
                cwd="/repo",
                check=True,
            )
    finally:
        volume.commit()  # keep every answer written so far; predict resumes from them
        server.terminate()
        server.wait(timeout=120)


def _smoke_check(path: str, mode: str) -> None:
    """Fail fast on the first rows of a pass, before the long passes spend GPU time. ``mode``: route or probe."""
    import json

    rows = [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
    if not rows:
        raise RuntimeError(f"smoke {mode}: no rows written to {path}")
    for r in rows:
        probs = r.get("statement_probs") or {}
        missing = [k for k, v in probs.items() if v is None]
        if mode == "route":
            # An answer opens with SR:, or with Heart rate: under --measurement-lines (agent S).
            if r.get("reasoning") or not (r.get("content") or "").lstrip().startswith(("SR:", "Heart rate:")):
                raise RuntimeError(f"smoke route: ECG {r['ecg_id']} reasoning={bool(r.get('reasoning'))} "
                                   f"content={(r.get('content') or '')[:60]!r}; the forced channel is not applied")
            if missing or (r.get("usage") or {}).get("completion_tokens", 0) > 120:
                raise RuntimeError(f"smoke route: ECG {r['ecg_id']} P(yes) missing for {missing} or answer too long "
                                   f"({(r.get('usage') or {}).get('completion_tokens')} tokens)")
        elif missing or len(probs) != 9:
            raise RuntimeError(f"smoke probe: ECG {r['ecg_id']} P(yes) missing for {missing or 'all'}; probe reply "
                               "shape is not what predict.probe_yes_prob reads")
    print(f"[smoke] {mode} ok on {len(rows)} rows: {path}", flush=True)


@app.function(image=serve_image, gpu="B200", volumes={str(MOUNT): volume}, timeout=3 * 3600)
def predict_lora(rows: str, out_dir: str, loras: str, passes: str, smoke_model: str = "M") -> None:
    """One base server with LoRA adapters attached (no merged 60 GB copies), several predict passes on it.

    ``loras``: comma list NAME=ADAPTER_DIR (served as model NAME; the base model is served as ``base``).
    ``passes``: ``;``-separated ``OUT_NAME|MODEL|PREDICT FLAGS``; each pass writes ``<out_dir>/<OUT_NAME>.jsonl``
    (a separate file per pass, so a pass is never skipped as "already done" by another pass's rows).
    Before the passes, a 3-row smoke (forced route and probe on ``smoke_model``, and probe on base) must pass
    ``_smoke_check``; otherwise the run stops within minutes of the server start. Empty ``smoke_model`` skips it.
    """
    modules = [kv for kv in loras.split(",") if kv.strip()]
    cmd = [
        "vllm", "serve", GLIMMER, "--revision", GLIMMER_REVISION, "--served-model-name", "base",
        "--chat-template", f"/repo/{ECG_ROUTE_TEMPLATE}", "--max-model-len", "8192",
        "--limit-mm-per-prompt", '{"image": 1}',
        "--reasoning-parser", "muse_glimmer", "--tool-call-parser", "muse_glimmer", "--port", "8000",
        "--enable-lora", "--max-loras", str(max(1, len(modules))), "--max-lora-rank", "64",
        "--lora-modules", *modules,
    ]
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    server = subprocess.Popen(cmd)
    try:
        _wait_for_server(server)
        smoke = [] if not smoke_model else [
            ("smoke-route", smoke_model, "--variant clean --limit 3 --answer-route user", "route"),
            ("smoke-probe", smoke_model, "--variant clean --limit 3 --probe", "probe"),
            ("smoke-probe-base", "base", "--variant clean --limit 3 --probe", "probe"),
        ]
        for out_name, model, flags, mode in smoke:
            path = f"{out_dir}/{out_name}.jsonl"
            Path(path).unlink(missing_ok=True)
            subprocess.run(
                ["python", "-m", "inek3.ecg.predict", "--rows", rows, "--out", path, "--base-url",
                 "http://localhost:8000/v1", "--model", model, "--workers", "3", *shlex.split(flags)],
                cwd="/repo", check=True,
            )
            _smoke_check(path, mode)
        for spec in passes.split(";"):
            if not spec.strip():
                continue
            out_name, model, flags = (part.strip() for part in spec.split("|", 2))
            subprocess.run(
                [
                    "python", "-m", "inek3.ecg.predict", "--rows", rows, "--out", f"{out_dir}/{out_name}.jsonl",
                    "--base-url", "http://localhost:8000/v1", "--model", model, "--workers", "32", *shlex.split(flags),
                ],
                cwd="/repo",
                check=True,
            )
            volume.commit()
    finally:
        volume.commit()
        server.terminate()
        server.wait(timeout=120)


@app.function(image=serve_image, gpu="B200", volumes={str(MOUNT): volume}, timeout=6 * 3600)
def run_eval_lora(rows: str, out_dir: str, adapter: str = "", models: str = "base,ecg", seeds: str = "0,1,2",
                  controls: str = "", prevalence: str = "", extra: str = "") -> None:
    """The ECG eval command as the jury runs it: the launch line ``inek3/ecg/serve.sh`` (base Glimmer as ``base``,
    ``adapter`` as ``ecg``), then ``inek3.ecg.run_eval`` for each of ``models`` against it. Base runs first, so a
    later model gets ``--base-out`` and the paired difference. ``rows`` and ``controls`` are paths on the Volume or
    ``hf:`` specs; ``extra`` holds run_eval's other flags (e.g. ``--part all --answer-route free``).

        modal run --detach inek3/modal/ecg_pipeline.py::run_eval_lora --rows /mnt/halo/ecg/final/test.jsonl \\
            --out-dir /mnt/halo/eval/fold10 --adapter /mnt/halo/checkpoints/<run>/checkpoint-<n> \\
            --controls /mnt/halo/ecg/final/test-controls.jsonl --prevalence /repo/inek3/ecg/<prevalence>.json
    """
    names = [m.strip() for m in models.split(",") if m.strip()]
    if "ecg" in names and not adapter:
        raise ValueError("model 'ecg' needs --adapter")
    cmd = ["bash", "/repo/inek3/ecg/serve.sh", *([adapter] if adapter else [])]
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "VLLM_SERVER_URL": "http://localhost:8000/v1", "VLLM_IMAGE": VLLM_IMAGE}
    server = subprocess.Popen(cmd)
    try:
        _wait_for_server(server)
        for name in names:
            flags = ["--model", name, "--rows", rows, "--out", f"{out_dir}/{name}", "--seeds", seeds]
            if controls:
                flags += ["--controls", controls]
            if prevalence:
                flags += ["--prevalence", prevalence]
            if name != "base" and "base" in names:
                flags += ["--base-out", f"{out_dir}/base"]
            logger.info(f"[run_eval_lora] {name}: {shlex.join(flags + shlex.split(extra))}")
            subprocess.run(["python", "-m", "inek3.ecg.run_eval", *flags, *shlex.split(extra)], cwd="/repo",
                           env=env, check=True)
            volume.commit()
    finally:
        volume.commit()
        server.terminate()
        server.wait(timeout=120)
