"""ECGBench ptb-test rows (``inek3.ecg.ecgbench``) on Modal CPU, in an app of its own so that its image never builds
with a run of ecg_pipeline.py. It writes to the same Volume and reads the PTB-XL tables ``ecg_pipeline.fetch`` left.
Run from the repo root (``<rows>``: the fold-9 eval rows, e.g. /mnt/halo/ecg/g1/val-la-meas.jsonl):
    modal run --detach inek3/modal/ecgbench_build.py::ecgbench_build --extra "--question-from <rows> --smoke-from <rows>"
"""

import shlex
import subprocess
from pathlib import Path

import modal

# As in ecg_pipeline.py (test_ecgbench holds them equal): the Volume's mount and the tables fetch writes there.
MOUNT = Path("/mnt/halo")
PTBXL_DIR = MOUNT / "ecg" / "raw" / "ptb-xl-1.0.3"
TWELVE_SL_FEATURES = MOUNT / "ecg" / "raw" / "ptb-xl-plus" / "12sl_features.csv"
TWELVE_SL_STATEMENTS = MOUNT / "ecg" / "raw" / "ptb-xl-plus" / "12sl_statements.csv"
# PULSE-ECG/ECGBench states no licence: its images stay on the Volume.
ECGBENCH_REVISION = "cc7bfe06da6b7ca5b4e890d95e1a4099e4b248e2"
ECGBENCH_URL = (f"https://huggingface.co/datasets/PULSE-ECG/ECGBench/resolve/{ECGBENCH_REVISION}/"
                "ptb-test/test-00000-of-00001.parquet")
ECGBENCH_DIR = MOUNT / "ecgbench"
BUILD_CPUS = 32
# Inside the container Modal imports this file from /root, where parents[2] does not exist.
REPO_ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/repo")

app = modal.App("inek3-ecgbench")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

# Pillow as in ecg_pipeline's build_image, so the JPEGs come from the encoder of the training renders. pyarrow reads
# the parquet; tesseract reads the printed headers.
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("curl", "tesseract-ocr")
    .pip_install("numpy==1.26.4", "pillow==10.3.0", "pyarrow==17.0.0")
    .env({"PYTHONPATH": "/repo"})
    .add_local_dir(REPO_ROOT / "inek3", remote_path="/repo/inek3", ignore=["**/__pycache__"])
)


@app.function(image=image, volumes={str(MOUNT): volume}, cpu=BUILD_CPUS, memory=32768, timeout=2 * 3600)
def ecgbench_build(extra: str = "") -> None:
    """Download ECGBench ptb-test at ``ECGBENCH_REVISION`` once (3.08 GB), then run ``inek3.ecg.ecgbench build`` into
    /mnt/halo/ecgbench with the Volume's PTB-XL and 12SL tables; ``extra`` holds its other flags."""
    parquet = ECGBENCH_DIR / "raw" / ECGBENCH_REVISION / "test-00000-of-00001.parquet"
    if not parquet.exists():
        parquet.parent.mkdir(parents=True, exist_ok=True)
        partial = parquet.with_suffix(".part")
        subprocess.run(["curl", "-fL", "--retry", "5", "-o", str(partial), ECGBENCH_URL], check=True)
        partial.rename(parquet)
        volume.commit()
    cmd = [
        "python", "-m", "inek3.ecg.ecgbench", "build", "--parquet", str(parquet), "--ptbxl", str(PTBXL_DIR),
        "--heart-rates", str(TWELVE_SL_FEATURES), "--twelve-sl", str(TWELVE_SL_STATEMENTS),
        "--out-dir", str(ECGBENCH_DIR), "--workers", str(BUILD_CPUS), *shlex.split(extra),
    ]
    try:
        subprocess.run(cmd, cwd="/repo", check=True)
    finally:
        volume.commit()
