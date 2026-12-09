"""DRAFT (inek[3], research/04-training). Train Muse Glimmer 30B LoRA with Halo on Modal, one B200.

Not run yet. Nothing here has touched Modal. Read research/04-training.md, section 4, before using it.

What it does:
  prefetch_model   CPU container: downloads the 59.55 GB release at the pinned revision into a Volume (once).
  fetch_dataset    CPU container: downloads our HF dataset at a pinned commit into the data Volume.
  train            B200 container: runs exactly `python scripts/training/sft.py <config> ...` from the
                   branch checkout mounted at /workspace, tees the log and GPU memory to the runs Volume,
                   writes run_manifest.json (seed, commits, hashes, hardware).
  merge            CPU container with a lot of RAM: merge_peft_adapters.py (needed for plan B / GRPO stage).
  push             CPU container: uploads an adapter (or merged) directory to a private HF repo.

Usage (from the root of the private Halo checkout, branch `work`, after `modal setup`):
  modal run competition/ecg/modal_train.py --action prefetch_model
  modal run competition/ecg/modal_train.py --action fetch_dataset --dataset-repo inek3/ecg-sft-pilot \
      --dataset-rev <commit> --dataset-dir ecg-sft-pilot
  modal run --detach competition/ecg/modal_train.py --action train \
      --config competition/ecg/configs/pilot-lora.yaml --run pilot-a --seed 1234
  modal run competition/ecg/modal_train.py --action push --run pilot-a --hub-repo inek3/glimmer-ecg-pilot

Another workspace's credits: `MODAL_TOKEN_ID=... MODAL_TOKEN_SECRET=... modal run ...` (or a profile, see the
report). Secrets and Volumes are per workspace, so create `huggingface-secret` there too.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import modal

# --------------------------------------------------------------------------------------------------------------
# Constants. Keep them in one place so run_manifest.json can record them.
# --------------------------------------------------------------------------------------------------------------
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"  # human-docs/modal.md:33
MODEL_ID = "meta-models/Muse-Glimmer-30B"
MODEL_REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"  # pinned by every Glimmer recipe
B200_USD_PER_HOUR = 7.49

# The checkout this file lives in. In the fork it sits at competition/ecg/modal_train.py, so the repo root is
# two levels up; HALO_REPO overrides that (for example when running this draft from research/04-training).
REPO_ROOT = Path(os.environ.get("HALO_REPO", Path(__file__).resolve().parents[2]))

HF_MOUNT = "/mnt/hf"  # Hugging Face cache (model weights), read by every run
DATA_MOUNT = "/mnt/data"  # datasets at pinned commits
RUNS_MOUNT = "/mnt/runs"  # checkpoints, logs, manifests

app = modal.App("inek3-ecg-train")

hf_volume = modal.Volume.from_name("ecg-hf-cache", create_if_missing=True, version=2)
data_volume = modal.Volume.from_name("ecg-data", create_if_missing=True, version=2)
runs_volume = modal.Volume.from_name("ecg-runs", create_if_missing=True, version=2)

COMMON_ENV = {
    "PYTHONPATH": "/workspace",
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "HF_HOME": HF_MOUNT,
    "HF_DATASETS_CACHE": f"{RUNS_MOUNT}/hf-datasets-cache",  # the VLM map writes image Arrow files here
    "TMPDIR": "/tmp",
    "HALO_DATA_ROOT": RUNS_MOUNT,
    "HALO_IN_CONTAINER": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
}

# The 1.3.0 image's own Halo has no Glimmer support (README.md:126). Replace its source tree with our branch
# checkout at /workspace, where the image's editable install and PYTHONPATH already point (Dockerfile:103-106,338).
# Python dependencies are unchanged between v1.3.0 and the competition tip except the optional whitecircle pin
# (pyproject.toml diff), which only the GRPO scoring step needs.
_IGNORE = [
    ".git",
    "**/__pycache__",
    "checkpoints",
    "**/*.parquet",
    "**/*.png",
    "**/*.jpg",
    "**/*.safetensors",
    "research",
    "trajectories",
    ".venv",
]

train_image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .run_commands(
        # Only matters on the legacy Image Builder (human-docs/modal.md:37-41); harmless on 2025.06.
        "pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12'",
        "pip install 'whitecircle>=0.2.0,<0.3.0'",  # competition-branch pin; Discord: use >=0.2.0
        # Drop the 1.3.0 sources so no stale module of the image survives under our tree.
        "rm -rf /workspace/halo /workspace/scripts /workspace/examples /workspace/jinja-templates /workspace/competition",
    )
    .env(COMMON_ENV)
    .add_local_dir(str(REPO_ROOT), remote_path="/workspace", copy=True, ignore=_IGNORE)
)

cpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("huggingface_hub[hf_xet]>=0.34", "hf_transfer", "datasets>=4.0", "pillow")
    .env({"HF_HOME": HF_MOUNT, "HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HUB_DISABLE_TELEMETRY": "1"})
)

HF_SECRET = modal.Secret.from_name("huggingface-secret")  # HF_TOKEN=hf_... (write scope for push)


# --------------------------------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------------------------------
def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _gpu_sampler(csv_path: Path, stop: threading.Event, every_s: float = 10.0) -> None:
    """Append nvidia-smi memory/utilisation readings; peak memory goes in the manifest (as Halo's own status rows
    report peak by nvidia-smi, muse-glimmer.md:69)."""
    with open(csv_path, "a") as out:
        while not stop.is_set():
            reading = subprocess.run(
                ["nvidia-smi", "--query-gpu=timestamp,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
            ).stdout.strip()
            out.write(reading + "\n")
            out.flush()
            stop.wait(every_s)


def _peak_mib(csv_path: Path) -> int | None:
    peaks = []
    for line in csv_path.read_text().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2 and parts[1].isdigit():
            peaks.append(int(parts[1]))
    return max(peaks) if peaks else None


def _committer(volume: modal.Volume, stop: threading.Event, every_s: float = 600.0) -> None:
    """Volumes v2 also commit in the background; an explicit commit every 10 min bounds what a crash can lose."""
    while not stop.wait(every_s):
        try:
            volume.commit()
        except Exception as error:  # a commit failure must not kill the run
            print(f"[modal_train] volume commit failed: {error}", flush=True)


# --------------------------------------------------------------------------------------------------------------
# Functions
# --------------------------------------------------------------------------------------------------------------
@app.function(image=cpu_image, volumes={HF_MOUNT: hf_volume}, secrets=[HF_SECRET], cpu=8.0, timeout=3 * 3600)
def prefetch_model() -> dict:
    """Download the release once into the HF-cache Volume. On CPU so no GPU minute pays for the ~60 GB pull."""
    from huggingface_hub import snapshot_download

    started = time.time()
    path = snapshot_download(MODEL_ID, revision=MODEL_REVISION, max_workers=16)
    hf_volume.commit()
    size = sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file())
    return {"path": path, "bytes": size, "seconds": round(time.time() - started, 1)}


@app.function(image=cpu_image, volumes={DATA_MOUNT: data_volume}, secrets=[HF_SECRET], cpu=8.0, memory=32768,
              timeout=2 * 3600)
def fetch_dataset(repo: str, revision: str, local_dir: str) -> dict:
    """Load our HF dataset at a pinned commit and write it with save_to_disk. Halo reads a local directory only if
    save_to_disk wrote it (halo/data/sources/loading.py:88-100); a raw parquet snapshot directory would not load.
    The pin record goes BESIDE the dataset folder, never inside it."""
    from datasets import load_dataset

    target = Path(DATA_MOUNT) / local_dir
    dataset = load_dataset(repo, revision=revision)  # DatasetDict with train / validation
    dataset.save_to_disk(str(target))
    record = {
        "repo": repo,
        "revision": revision,
        "splits": {name: split.num_rows for name, split in dataset.items()},
        "fingerprints": {name: split._fingerprint for name, split in dataset.items()},
    }
    (Path(DATA_MOUNT) / f"{local_dir}.PIN.json").write_text(json.dumps(record, indent=2))
    data_volume.commit()
    return record


@app.function(
    image=train_image,
    gpu="B200",  # "B200+" may land on a B300 billed as B200 (modal.com/docs/guide/gpu); keep B200 for comparability
    cpu=16.0,
    memory=131072,  # MiB of host RAM; image decoding in 8 dataloader workers
    volumes={HF_MOUNT: hf_volume, DATA_MOUNT: data_volume, RUNS_MOUNT: runs_volume},
    secrets=[HF_SECRET],
    timeout=20 * 3600,
    retries=0,  # a retried container would restart from step 0 and bill again; resume deliberately instead
)
def train(config: str, run: str, seed: int, extra_args: list[str], meta: dict) -> dict:
    os.chdir("/workspace")
    out_dir = Path(RUNS_MOUNT) / run
    out_dir.mkdir(parents=True, exist_ok=True)
    data_volume.reload()
    hf_volume.reload()

    command = [
        sys.executable,
        "scripts/training/sft.py",
        config,
        f"--output_dir={out_dir}",
        f"--seed={seed}",
        f"--data_seed={seed}",
        "--report_to=none",
        *extra_args,
    ]
    manifest = {
        "run": run,
        "command": " ".join(command),
        "config": config,
        "config_sha256": _sha256(Path(config)),
        "seed": seed,
        "image": HALO_IMAGE,
        "model": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "gpu": subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
        ).stdout.strip(),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        **meta,  # git commit of the checkout, base_commit, dataset repo/revision: filled by the local entrypoint
    }
    pins = sorted(Path(DATA_MOUNT).glob("*.PIN.json"))
    manifest["dataset_pins"] = {p.name: json.loads(p.read_text()) for p in pins}
    (out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2), flush=True)

    stop = threading.Event()
    gpu_csv = out_dir / "gpu_memory.csv"
    threads = [
        threading.Thread(target=_gpu_sampler, args=(gpu_csv, stop), daemon=True),
        threading.Thread(target=_committer, args=(runs_volume, stop), daemon=True),
    ]
    for thread in threads:
        thread.start()

    started = time.time()
    with open(out_dir / "train_stdout.log", "a") as log:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert process.stdout is not None
        for line in process.stdout:  # live in `modal app logs`, and kept on the Volume
            sys.stdout.write(line)
            log.write(line)
        returncode = process.wait()
    stop.set()

    hours = (time.time() - started) / 3600
    manifest.update(
        {
            "returncode": returncode,
            "wall_hours": round(hours, 3),
            "estimated_cost_usd_b200": round(hours * B200_USD_PER_HOUR, 2),  # trainer only; startup excluded
            "peak_gpu_mib": _peak_mib(gpu_csv),
            "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
    )
    (out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2))
    runs_volume.commit()
    return manifest


@app.function(
    image=train_image,
    cpu=16.0,
    memory=262144,  # the merge loads the 60 GB bf16 model on the host; leave headroom (unverified need)
    volumes={HF_MOUNT: hf_volume, RUNS_MOUNT: runs_volume},
    secrets=[HF_SECRET],
    timeout=3 * 3600,
)
def merge(run: str, checkpoint: str) -> str:
    """Fold an adapter into the base: needed for an all-linear adapter (vLLM ignores tower/projector LoRA on
    Glimmer) and as the start point of the GRPO stage. checkpoints.md 'LoRA adapters on vLLM'; peft.md 'Merging'."""
    os.chdir("/workspace")
    adapter = Path(RUNS_MOUNT) / run / checkpoint
    output = Path(RUNS_MOUNT) / f"{run}-merged"
    subprocess.run(
        [
            sys.executable,
            "scripts/after_training/merge_peft_adapters.py",
            "--adapter_dir",
            str(adapter),
            "--output_dir",
            str(output),
            "--base_revision",
            MODEL_REVISION,
        ],
        check=True,
    )
    runs_volume.commit()
    return str(output)


@app.function(image=cpu_image, volumes={RUNS_MOUNT: runs_volume}, secrets=[HF_SECRET], cpu=4.0, timeout=3 * 3600)
def push(run: str, checkpoint: str, hub_repo: str) -> str:
    """Upload a directory to a PRIVATE repo. Make it public only at the final submission (manifest section 7)."""
    from huggingface_hub import HfApi

    source = Path(RUNS_MOUNT) / run / checkpoint if checkpoint else Path(RUNS_MOUNT) / run
    api = HfApi()
    api.create_repo(hub_repo, private=True, exist_ok=True)
    commit = api.upload_folder(folder_path=str(source), repo_id=hub_repo, commit_message=f"{run}/{checkpoint}")
    return str(commit)


# --------------------------------------------------------------------------------------------------------------
# Local entrypoint
# --------------------------------------------------------------------------------------------------------------
def _git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(REPO_ROOT), *args], capture_output=True, text=True).stdout.strip()


@app.local_entrypoint()
def main(
    action: str = "train",
    config: str = "",
    run: str = "",
    seed: int = 1234,
    extra: str = "",
    dataset_repo: str = "",
    dataset_rev: str = "",
    dataset_dir: str = "",
    checkpoint: str = "",
    hub_repo: str = "",
) -> None:
    if action == "prefetch_model":
        print(prefetch_model.remote())
    elif action == "fetch_dataset":
        print(fetch_dataset.remote(dataset_repo, dataset_rev, dataset_dir))
    elif action == "train":
        if not config or not run:
            raise SystemExit("--config and --run are required")
        if _git("status", "--porcelain"):
            print("WARNING: uncommitted changes; the manifest's git commit will not describe this run exactly")
        meta = {
            "git_commit": _git("rev-parse", "HEAD"),
            "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
            "git_dirty": bool(_git("status", "--porcelain")),
        }
        result = train.remote(config, run, seed, [a for a in extra.split() if a], meta)
        print(json.dumps(result, indent=2))
        if result.get("returncode"):
            raise SystemExit(result["returncode"])
    elif action == "merge":
        print(merge.remote(run, checkpoint))
    elif action == "push":
        print(push.remote(run, checkpoint, hub_repo))
    else:
        raise SystemExit(f"unknown --action {action}")
