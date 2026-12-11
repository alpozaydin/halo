#!/usr/bin/env python3
"""Extract per-step RL training telemetry from Halo logs and exact HF Jobs billing ledger."""

from __future__ import annotations

import argparse
import ast
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

# Official HF Jobs GPU/CPU pricing (USD/hr, verified Dec 2026)
FLAVOR_USD_PER_HR: dict[str, float] = {
    "cpu-basic": 0.01,
    "cpu-upgrade": 0.03,
    "h200": 5.00,
    "h200x2": 10.00,
    "h200x4": 20.00,
    "h200x8": 40.00,
    "a100-large": 2.50,
}

# Match Halo / HF Trainer dictionary log lines printed each step
_STEP_DICT_RE = re.compile(r"(\{'loss': .*?\})\s*$")
_WANDB_URL_RE = re.compile(r"(https://(?:wandb\.ai|forge\.coreweave\.com/wandb)/\S+)")


def parse_halo_log(log_path: Path) -> dict[str, Any]:
    text = log_path.read_text(encoding="utf-8", errors="replace")
    steps: list[dict[str, Any]] = []
    wandb_urls: list[str] = []

    for line in text.splitlines():
        m_wb = _WANDB_URL_RE.search(line)
        if m_wb:
            url = m_wb.group(1).rstrip(".,)")
            if url not in wandb_urls:
                wandb_urls.append(url)
        m = _STEP_DICT_RE.search(line)
        if m:
            raw = m.group(1)
            # Replace nan/inf literals if any so literal_eval works safely
            safe = re.sub(r"\bnan\b", "None", raw)
            safe = re.sub(r"\binf\b", "None", safe)
            try:
                rec = ast.literal_eval(safe)
                if isinstance(rec, dict) and "loss" in rec:
                    rec["_step_idx"] = len(steps) + 1
                    steps.append(rec)
            except Exception:
                continue

    return {
        "log_path": str(log_path),
        "n_steps": len(steps),
        "wandb_urls": wandb_urls,
        "steps": steps,
    }


def fetch_hf_billing_ledger(project_filter: str = "cardiolab", since_iso: str = "2026-12-10T00:00:00+00:00") -> dict[str, Any]:
    from huggingface_hub import HfApi, get_token

    tok = get_token()
    if not tok:
        raise RuntimeError("HF token missing; run `hf auth login` first.")
    api = HfApi(token=tok)
    since_dt = datetime.fromisoformat(since_iso)

    rows: list[dict[str, Any]] = []
    total_usd = 0.0
    for j in api.list_jobs():
        created = getattr(j, "created_at", None)
        if created is None:
            continue
        if isinstance(created, str):
            created_dt = datetime.fromisoformat(created.replace("Z", "+00:00"))
        else:
            created_dt = created
        if created_dt < since_dt:
            continue

        labels = getattr(j, "labels", None) or {}
        # Include all jobs from this project window
        flavor = getattr(j, "flavor", "unknown")
        status_obj = getattr(j, "status", None)
        stage = getattr(status_obj, "stage", "UNKNOWN") if status_obj else "UNKNOWN"

        # Compute exact billed wall time from job details when available
        # Note: HfApi.inspect_job has started_at/finished_at if not on list item
        started = getattr(j, "started_at", None) or getattr(status_obj, "started_at", None)
        finished = getattr(j, "finished_at", None) or getattr(status_obj, "finished_at", None)
        if started is None or finished is None:
            try:
                insp = api.inspect_job(job_id=j.id)
                st_insp = getattr(insp, "status", None)
                started = getattr(insp, "started_at", None) or getattr(st_insp, "started_at", None)
                finished = getattr(insp, "finished_at", None) or getattr(st_insp, "finished_at", None)
                if not labels:
                    labels = getattr(insp, "labels", None) or {}
            except Exception:
                pass

        label_str = json.dumps(labels)
        if project_filter and project_filter not in label_str.lower() and "probe" not in label_str.lower():
            # Keep all jobs created after Dec 11 00:00 UTC or matching cardiolab
            if created_dt < datetime.fromisoformat("2026-12-10T21:00:00+00:00"):
                continue

        dur_s = 0.0
        if started is not None and finished is not None:
            s_dt = datetime.fromisoformat(started.replace("Z", "+00:00")) if isinstance(started, str) else started
            f_dt = datetime.fromisoformat(finished.replace("Z", "+00:00")) if isinstance(finished, str) else finished
            dur_s = max(0.0, (f_dt - s_dt).total_seconds())

        rate = FLAVOR_USD_PER_HR.get(str(flavor), 0.0)
        cost_usd = dur_s / 3600.0 * rate
        total_usd += cost_usd
        rows.append(
            {
                "job_id": j.id,
                "created_at": created_dt.isoformat(),
                "flavor": str(flavor),
                "stage": str(stage),
                "labels": labels,
                "duration_s": round(dur_s, 1),
                "rate_usd_per_hr": rate,
                "cost_usd": round(cost_usd, 4),
            }
        )

    rows.sort(key=lambda r: r["created_at"])
    return {
        "total_jobs": len(rows),
        "total_usd": round(total_usd, 4),
        "remaining_of_80_usd": round(80.0 - total_usd, 4),
        "jobs": rows,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--logs", nargs="*", default=[], help="Paths to Halo train.log / run.log files")
    p.add_argument("--ledger", action="store_true", help="Query HF API for exact billing ledger")
    p.add_argument("--out-json", required=True)
    args = p.parse_args()

    out: dict[str, Any] = {"runs": {}}
    for lp in args.logs:
        path = Path(lp)
        out["runs"][path.stem] = parse_halo_log(path)
    if args.ledger:
        out["billing_ledger"] = fetch_hf_billing_ledger()

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote telemetry to {out_path}")
    for name, r in out["runs"].items():
        print(f"  run={name}: {r['n_steps']} steps, wandb={r['wandb_urls']}")
    if "billing_ledger" in out:
        bl = out["billing_ledger"]
        print(f"  HF ledger: {bl['total_jobs']} jobs, total=${bl['total_usd']:.2f} (remaining=${bl['remaining_of_80_usd']:.2f})")


if __name__ == "__main__":
    main()
