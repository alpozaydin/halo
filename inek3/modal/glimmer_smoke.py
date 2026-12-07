"""Smoke test: Halo's stock Muse Glimmer 30B LoRA recipe for 20 steps on one Modal B200.

Proves that our Modal workspace, the Halo 1.3.0 Blackwell image and the Glimmer download all work
before we spend on a real run. Expected: about 89.8 GiB peak, loss near 0.99 -> 0.93 (agent-docs/models/muse-glimmer.md).

The image's own /workspace holds the Halo 1.3.0 release, which has no Glimmer recipe, so this job mounts our
checkout at /repo and runs its code (PYTHONPATH puts /repo ahead of the image's copy).

Run from the repo root:
    modal run inek3/modal/glimmer_smoke.py

Checkpoints and the HF cache live on the Modal Volume "halo-runs", so the second run skips the 60 GB download.
No Hugging Face secret is needed: Glimmer and UltraChat are public and not gated.
"""
import logging
import subprocess
from pathlib import Path

import modal

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(message)s")

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
# Inside the container Modal imports this file from /root, where parents[2] does not exist.
REPO_ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/repo")
RECIPE = "examples/sft/muse_glimmer/muse-glimmer-30b-ultrachat-lora.yaml"

app = modal.App("inek3-glimmer-smoke")

image = (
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
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
        }
    )
    .add_local_dir(
        REPO_ROOT,
        remote_path="/repo",
        ignore=[".git", "tests", "agent-docs", "human-docs", "inek3", "**/__pycache__"],
    )
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(image=image, gpu="B200", volumes={"/mnt/halo": volume}, timeout=2 * 3600)
def smoke(max_steps: int = 20) -> int:
    for sub in ("hf", "hf/datasets", "tmp", "checkpoints"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], check=False)
    cmd = [
        "python", "scripts/training/sft.py", RECIPE,
        "--output_dir=/mnt/halo/checkpoints/glimmer-smoke",
        f"--max_steps={max_steps}",
        "--gradient_accumulation_steps=4",
        "--report_to=none",
        "--save_strategy=no",
    ]
    rc = subprocess.run(cmd, cwd="/repo").returncode
    volume.commit()
    return rc


@app.local_entrypoint()
def main(max_steps: int = 20) -> None:
    rc = smoke.remote(max_steps=max_steps)
    logger.info(f"smoke test exit code: {rc}")
    if rc != 0:
        raise SystemExit(rc)
