"""r3 CPU checks for the demo's Modal app (no Modal account, no GPU; building Modal objects contacts nothing).

    cd research/deep/r3/rerun/demo-v3/backend
    ECG_WITH_HEART_RATE=1 python -I -m pytest -q tests/test_modal_app_r3.py      # needs `modal` (1.6.4 used)
"""

from __future__ import annotations

import importlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
modal = pytest.importorskip("modal")
os.environ.setdefault("ECG_WITH_HEART_RATE", "1")
import modal_app  # noqa: E402


def test_image_pin_and_launch_fixes():
    assert modal_app.SERVING_IMAGE == "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
    sys.path.insert(0, str(modal_app.ROOTS["serving"]))
    gs = importlib.import_module("glimmer_serving")
    assert gs.SERVING_IMAGE == modal_app.SERVING_IMAGE
    cmd = modal_app.modal_install_cmd("1.6.4")
    assert "--break-system-packages" in cmd and "'modal==1.6.4'" in cmd and cmd.startswith("python3 -m pip")


def test_symlink_command(tmp_path):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    os.symlink(shutil.which("python3") or sys.executable, bindir / "python3")
    cmd = modal_app.PYTHON_SYMLINK_CMD.replace("/usr/local/bin/python", str(bindir / "python"))
    for _ in range(2):  # creates once, then no-op
        subprocess.run(["/bin/bash", "-c", cmd], env={"PATH": f"{bindir}:/bin"}, check=True)
    assert (bindir / "python").is_symlink()


def test_roots_from_this_copy_and_the_pushed_layout(tmp_path):
    r = modal_app.source_roots(BACKEND, environ={})
    assert (r["serving"] / "glimmer_serving.py").exists() and (r["team"] / "inek3/ecg/report.py").exists()
    repo = tmp_path / "halo-private"  # halo-private ege/research: inek3/ege/demo/backend + inek3/ege/research/serving-code
    (repo / "inek3/ecg").mkdir(parents=True)
    (repo / "inek3/ecg/report.py").write_text("")
    (repo / "inek3/ege/research/serving-code").mkdir(parents=True)
    (repo / "inek3/ege/research/serving-code/glimmer_serving.py").write_text("")
    be = repo / "inek3/ege/demo/backend"
    be.mkdir(parents=True)
    r = modal_app.source_roots(be, environ={})
    assert r["team"] == repo and r["serving"] == repo / "inek3/ege/research/serving-code"
    # r2's rule for the same layout pointed at folders that do not exist
    assert not (be.parents[1] / "r2-serving").exists() and not (be.parents[3] / "team-repos/halo-private").exists()
    r = modal_app.source_roots(be, environ={"INEK3_ROOT": "/x", "GLIMMER_SERVING_DIR": "/y"})
    assert r["team"] == Path("/x") and r["serving"] == Path("/y")


def test_app_objects_and_every_image_file_exists():
    assert all(p.is_file() for p, _ in modal_app.LOCAL_FILES)
    for name in ("prefetch", "Reader", "api", "store_gallery"):
        assert hasattr(modal_app, name), name
    assert modal_app.app.name == "ecg-reader"
