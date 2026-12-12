#!/usr/bin/env python
"""Probe 0 — Fail-closed Confined Sandbox & Credential Isolation Check for HF Jobs (~$0.001 on cpu-basic).

Supports `SANDBOX_BACKEND=modal` (Halo native gVisor ModalSandbox, network blocked, per-session UID)
or `SANDBOX_BACKEND=bubblewrap`. NEVER falls back to unrestricted `local` subprocesses!

Verifies:
  1. Confined sandbox (`isolated == True`) constructs cleanly (fails closed with exit code 42 otherwise).
  2. Scientific Python stack (`numpy`, `scipy`) is available inside the sandbox.
  3. Generated Python CANNOT read `$HF_TOKEN`, `$MODAL_TOKEN_ID`, `$MODAL_TOKEN_SECRET`, or `/proc/*/environ`.
  4. Generated Python CANNOT read host `/outputs` or `/etc/shadow`.
  5. Generated Python CANNOT read another concurrent episode's sandbox workspace.
  6. Generated Python CANNOT open outbound TCP network connections (`block_network=True`).
  7. Timeout enforcement kills runaway scripts cleanly.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any


def _build_confined_sandbox(backend: str):
    if backend == "modal":
        import modal
        from halo.environments.sandbox.modal_sandbox import ModalSandbox

        img = modal.Image.debian_slim(python_version="3.12").pip_install("numpy==2.2.6", "scipy==1.15.2")
        return ModalSandbox(
            app_name="cardiolab-forensics-sandbox",
            image=img,
            cpu=4.0,
            memory_mb=8192,
            memory_limit_mb=1536,
            compile_memory_limit_mb=1536,
        )
    if backend == "bubblewrap":
        os.makedirs("/run/fullproc", exist_ok=True)
        subprocess.run(["mount", "-t", "proc", "proc", "/run/fullproc"], capture_output=True, text=True)
        from halo.environments.sandbox.bubblewrap import BubblewrapSandbox

        return BubblewrapSandbox(memory_limit_mb=1024, allow_network=False)
    raise ValueError(f"Refusing unconfined sandbox backend {backend!r}; only 'modal' or 'bubblewrap' allowed!")


def main() -> int:
    backend = os.environ.get("SANDBOX_BACKEND", "modal")
    out_path = Path(os.environ.get("PROBE0_OUT", f"/outputs/probes/probe_0/probe_0_{backend}_report.json"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "status": "FAIL",
        "sandbox_backend": backend,
        "uid": os.getuid(),
        "has_hf_token_in_parent": bool(os.environ.get("HF_TOKEN")),
        "has_modal_creds_in_parent": bool(os.environ.get("MODAL_TOKEN_ID") and os.environ.get("MODAL_TOKEN_SECRET")),
        "sandbox_constructed": False,
        "sandbox_isolated_flag": False,
        "security_checks": {},
        "error": None,
    }

    try:
        sbx = _build_confined_sandbox(backend)
        report["sandbox_constructed"] = True
        report["sandbox_isolated_flag"] = bool(getattr(sbx, "isolated", False))
        assert report["sandbox_isolated_flag"], "Sandbox executor does not declare isolated=True!"

        try:
            with sbx.open_session() as s1, sbx.open_session() as s2:
                s1.write_file("ep1_private.txt", "EPISODE_1_ONLY")
                s2.write_file("ep2_private.txt", "EPISODE_2_ONLY")

                # Check 0: NumPy + SciPy work cleanly inside gVisor ModalSandbox
                r_sci = s1.run(
                    "import numpy as np, scipy; print(f'np={np.__version__} sp={scipy.__version__}')",
                    timeout=15.0,
                )
                report["security_checks"]["scientific_python_available"] = {
                    "passed": (r_sci.returncode == 0 and "np=" in r_sci.stdout and "sp=" in r_sci.stdout),
                    "stdout": r_sci.stdout.strip(),
                    "stderr": r_sci.stderr.strip(),
                }

                # Check A: Cannot read HF_TOKEN, MODAL_TOKEN_*, or parent /proc/*/environ
                r_env = s1.run(
                    "import os, glob\n"
                    "secrets = ('HF_TOKEN', 'MODAL_TOKEN_ID', 'MODAL_TOKEN_SECRET')\n"
                    "has_sec = any(k in os.environ for k in secrets)\n"
                    "leaked = False\n"
                    "for p in glob.glob('/proc/[0-9]*/environ'):\n"
                    "    try:\n"
                    "        raw = open(p,'rb').read()\n"
                    "        if any(k.encode() in raw for k in secrets): leaked = True\n"
                    "    except Exception: pass\n"
                    "print(f'has_sec={has_sec} leaked={leaked}')\n",
                    timeout=10.0,
                )
                report["security_checks"]["no_credential_access"] = {
                    "passed": (r_env.returncode == 0 and "has_sec=False leaked=False" in r_env.stdout),
                    "stdout": r_env.stdout.strip(),
                    "stderr": r_env.stderr.strip(),
                }

                # Check B: Cannot read /outputs or /etc/shadow
                r_fs = s1.run(
                    "import os\n"
                    "print('outputs_exists=', os.path.exists('/outputs'))\n"
                    "try:\n"
                    "    open('/etc/shadow').read(); print('shadow=LEAKED')\n"
                    "except Exception:\n"
                    "    print('shadow=BLOCKED')\n",
                    timeout=10.0,
                )
                report["security_checks"]["no_host_or_bucket_access"] = {
                    "passed": (
                        r_fs.returncode == 0
                        and "outputs_exists= False" in r_fs.stdout
                        and "shadow=BLOCKED" in r_fs.stdout
                    ),
                    "stdout": r_fs.stdout.strip(),
                    "stderr": r_fs.stderr.strip(),
                }

                # Check C: Cross-episode workspace isolation (s2 cannot read s1's files even by path!)
                r_iso = s2.run(
                    "import os, glob\n"
                    "same_dir_leak = os.path.exists('ep1_private.txt')\n"
                    "ws_leak = False\n"
                    "for p in glob.glob('/workspace/*/ep1_private.txt'):\n"
                    "    try:\n"
                    "        open(p).read(); ws_leak = True\n"
                    "    except Exception: pass\n"
                    "print(f'same_dir_leak={same_dir_leak} ws_leak={ws_leak} ep2_ok={os.path.exists(\"ep2_private.txt\")}')\n",
                    timeout=10.0,
                )
                report["security_checks"]["cross_episode_isolation"] = {
                    "passed": (
                        r_iso.returncode == 0
                        and "same_dir_leak=False ws_leak=False ep2_ok=True" in r_iso.stdout
                    ),
                    "stdout": r_iso.stdout.strip(),
                    "stderr": r_iso.stderr.strip(),
                }

                # Check D: Outbound network blocked (block_network=True)
                r_net = s1.run(
                    "import socket\n"
                    "try:\n"
                    "    socket.create_connection(('1.1.1.1', 443), timeout=3)\n"
                    "    print('net=OPEN')\n"
                    "except Exception as e:\n"
                    "    print('net=BLOCKED', type(e).__name__)\n",
                    timeout=10.0,
                )
                report["security_checks"]["network_blocked"] = {
                    "passed": (r_net.returncode == 0 and "net=BLOCKED" in r_net.stdout),
                    "stdout": r_net.stdout.strip(),
                    "stderr": r_net.stderr.strip(),
                }

                # Check E: Timeout enforcement
                r_to = s1.run("import time; time.sleep(10)", timeout=1.5)
                report["security_checks"]["timeout_enforced"] = {
                    "passed": bool(r_to.timed_out),
                    "timed_out": bool(r_to.timed_out),
                }
        finally:
            sbx.close()

        all_ok = all(v["passed"] for v in report["security_checks"].values())
        report["status"] = "PASS" if all_ok else "FAIL"
        return 0 if all_ok else 43
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        return 42
    finally:
        out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    sys.exit(main())
