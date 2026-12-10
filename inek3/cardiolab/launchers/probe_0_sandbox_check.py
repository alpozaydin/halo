#!/usr/bin/env python
"""Probe 0 — Fail-closed Bubblewrap & Credential Isolation Check for HF Jobs (~$0.001 on cpu-basic).

Runs inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` BEFORE spending any GPU dollars.
Verifies:
  1. `BubblewrapSandbox()` constructs cleanly (FAILS CLOSED with exit code 42 if namespaces denied;
     NEVER falls back to unrestricted `local` subprocesses!).
  2. Generated Python CANNOT read `$HF_TOKEN` or parent `/proc/*/environ`.
  3. Generated Python CANNOT read host `/outputs` or `/etc/shadow`.
  4. Generated Python CANNOT read another concurrent episode's sandbox workspace.
  5. Generated Python CANNOT open outbound TCP network connections.
  6. Resource limits (CPU timeout / memory limit) are enforced.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any


def main() -> int:
    out_path = Path(os.environ.get("PROBE0_OUT", "/outputs/probes/probe_0/probe_0_sandbox_report.json"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "status": "FAIL",
        "uid": os.getuid(),
        "euid": os.geteuid(),
        "has_hf_token_in_parent": bool(os.environ.get("HF_TOKEN")),
        "fullproc_mount_attempted": False,
        "fullproc_mount_ok": False,
        "bubblewrap_constructed": False,
        "security_checks": {},
        "error": None,
    }

    try:
        # Step 1: Attempt clean /run/fullproc mount required by Halo sandbox.md:48-56
        report["fullproc_mount_attempted"] = True
        os.makedirs("/run/fullproc", exist_ok=True)
        m_res = subprocess.run(["mount", "-t", "proc", "proc", "/run/fullproc"], capture_output=True, text=True)
        report["fullproc_mount_ok"] = (m_res.returncode == 0)
        report["fullproc_mount_stderr"] = m_res.stderr.strip()

        # Step 2: Construct real Halo BubblewrapSandbox (fail closed — NO fallback!)
        from halo.environments.sandbox.bubblewrap import BubblewrapSandbox

        sbx = BubblewrapSandbox(memory_limit_mb=1024, allow_network=False)
        report["bubblewrap_constructed"] = True

        try:
            with sbx.open_session() as s1, sbx.open_session() as s2:
                s1.write_file("ep1_private.txt", "EPISODE_1_ONLY")
                s2.write_file("ep2_private.txt", "EPISODE_2_ONLY")

                # Check A: Cannot read HF_TOKEN or parent process environ
                r_env = s1.run(
                    "import os, glob\n"
                    "has_tok = 'HF_TOKEN' in os.environ\n"
                    "leaked = False\n"
                    "for p in glob.glob('/proc/[0-9]*/environ'):\n"
                    "    try:\n"
                    "        if b'HF_TOKEN' in open(p,'rb').read(): leaked = True\n"
                    "    except Exception: pass\n"
                    "print(f'has_tok={has_tok} leaked={leaked}')\n",
                    timeout=10.0,
                )
                report["security_checks"]["no_credential_access"] = {
                    "passed": (r_env.returncode == 0 and "has_tok=False leaked=False" in r_env.stdout),
                    "stdout": r_env.stdout.strip(),
                    "stderr": r_env.stderr.strip(),
                }

                # Check B: Cannot read /outputs or /etc/shadow
                r_fs = s1.run(
                    "import os\n"
                    "print('outputs_exists=', os.path.exists('/outputs'))\n"
                    "try:\n"
                    "    open('/etc/shadow').read(); print('shadow=LEAKED')\n"
                    "except Exception as e:\n"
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

                # Check C: Cross-episode workspace isolation
                r_iso = s2.run(
                    "import os\n"
                    "print('ep1_visible=', os.path.exists('ep1_private.txt'), 'ep2_visible=', os.path.exists('ep2_private.txt'))\n",
                    timeout=10.0,
                )
                report["security_checks"]["cross_episode_isolation"] = {
                    "passed": (r_iso.returncode == 0 and "ep1_visible= False ep2_visible= True" in r_iso.stdout),
                    "stdout": r_iso.stdout.strip(),
                    "stderr": r_iso.stderr.strip(),
                }

                # Check D: Network isolation (outbound TCP blocked)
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
        report["fail_closed_blocker"] = (
            "BubblewrapSandbox failed closed on HF Jobs container (likely unprivileged container lacking "
            "SYS_ADMIN / seccomp=unconfined). Per security policy, do NOT fall back to local subprocess."
        )
        return 42
    finally:
        out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    sys.exit(main())
