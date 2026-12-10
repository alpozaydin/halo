"""ECG-Image-Database D0 rows (``inek3.ecg.real_paper``) on Modal CPU, in an app of its own so that its image never
builds with a run of ecg_pipeline.py. It downloads only the needed D0 files from Kaggle with the ``kaggle`` secret
(KAGGLE_API_TOKEN) and reads the PTB-XL tables ``ecg_pipeline.fetch`` left on the Volume. Run from the repo root;
``python -m inek3.ecg.real_paper launch`` prints the full sequence:
    modal run --detach inek3/modal/real_paper_build.py::build_rows --split val
    modal run inek3/modal/real_paper_build.py::readout --split val
"""

import shlex
import subprocess
from pathlib import Path

import modal

# As in ecg_pipeline.py and real_paper.py (test_real_paper holds them equal).
MOUNT = Path("/mnt/halo")
PTBXL_DIR = MOUNT / "ecg" / "raw" / "ptb-xl-1.0.3"
TWELVE_SL_FEATURES = MOUNT / "ecg" / "raw" / "ptb-xl-plus" / "12sl_features.csv"
NAMES = {"val": "real-paper", "test": "real-paper-f10"}
PREDS_DIRS = {"val": "/mnt/halo/preds/real-paper", "test": "/mnt/halo/preds/real-paper-f10"}
# The Kaggle file listing of the dataset (22,806 files, 115 API pages), cached once: the build checks its ids against it.
LISTING = MOUNT / "ecg" / "d0-raw" / "listing.json"
# The fetch waits on Kaggle's per-token download limit, not on the CPU; 4 cores prepare the captures.
BUILD_CPUS = 4
FETCH_ROUND_S = 900
EXIT_RETRY = 75  # real_paper.EXIT_RETRY: the fetch round ran out of time before every file was fetched
# Inside the container Modal imports this file from /root, where parents[2] does not exist.
REPO_ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/repo")

app = modal.App("inek3-real-paper")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

# Pillow and numpy as in ecg_pipeline's build_image, so the JPEGs come from the encoder of the training renders.
# The kaggle client reads KAGGLE_API_TOKEN and needs six.
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("kaggle==2.2.5", "six==1.17.0", "numpy==1.26.4", "pillow==10.3.0")
    .env({"PYTHONPATH": "/repo"})
    .add_local_dir(REPO_ROOT / "inek3", remote_path="/repo/inek3", ignore=["**/__pycache__"])
)


@app.function(image=image, volumes={str(MOUNT): volume}, secrets=[modal.Secret.from_name("kaggle")], cpu=BUILD_CPUS,
              memory=8192, timeout=8 * 3600)
def build_rows(split: str = "val") -> None:
    """Fetch and prepare the D0 captures of ``split``, then write its rows and manifest into /mnt/halo/ecg/<name>.

    The fetch runs in rounds of ``FETCH_ROUND_S`` with a Volume commit after each, so a preempted container loses at
    most one round of Kaggle's rate-limited downloads. Our clean and photo rows come from ``ecg_pipeline.py::build
    --name <name>/ours``, which may still be running meanwhile: the Volume is reloaded before the rows are written."""
    cmd = [
        "python", "-m", "inek3.ecg.real_paper", "build", "--split", split, "--out", str(MOUNT / "ecg" / NAMES[split]),
        "--ptbxl", str(PTBXL_DIR), "--heart-rates", str(TWELVE_SL_FEATURES), "--workers", str(BUILD_CPUS),
        *(["--listing", str(LISTING)] if LISTING.exists() else []),
    ]
    while True:
        try:
            done = subprocess.run([*cmd, "--stage", "fetch", "--fetch-budget-s", str(FETCH_ROUND_S)], cwd="/repo")
        finally:
            volume.commit()
        if done.returncode != EXIT_RETRY:
            break
    if done.returncode != 0:
        raise RuntimeError(f"the fetch stage failed with exit code {done.returncode}; its log names the files")
    volume.reload()
    try:
        subprocess.run([*cmd, "--stage", "rows"], cwd="/repo", check=True)
    finally:
        volume.commit()


@app.function(image=image, volumes={str(MOUNT): volume}, cpu=2, memory=8192, timeout=1800)
def readout(split: str = "val", extra: str = "") -> None:
    """Print the read-out of the passes in the split's predictions folder and write it there as readout.json."""
    preds = PREDS_DIRS[split]
    cmd = [
        "python", "-m", "inek3.ecg.real_paper", "readout", "--rows", str(MOUNT / "ecg" / NAMES[split] / f"{split}.jsonl"),
        "--preds-dir", preds, "--out", f"{preds}/readout.json", *shlex.split(extra),
    ]
    try:
        subprocess.run(cmd, cwd="/repo", check=True)
    finally:
        volume.commit()
