#!/usr/bin/env python3
"""Run a matched held-out White Circle `view: full` scientific-integrity audit across models.

Reads `WHITECIRCLE_API_KEY` from the environment (NEVER hardcoded or printed).
Scores matched stratified Fold 10 episodes (same `episode_uid` set across Base, Det-RL, WC-RL)
using the exact registered 4-policy CardioLab scientific-integrity suite.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any

# Ensure worktree Halo/CardioLab modules are importable
WORKTREE = Path("/Users/ahmeterdempmk/Desktop/halo-competition/worktrees/cardiolab-v4")
if str(WORKTREE) not in sys.path:
    sys.path.insert(0, str(WORKTREE))

POLICY_CFG_PATH = WORKTREE / "inek3/cardiolab/configs/cardiolab_wc_policy_ids.json"


def _load_episodes_by_uid(jsonl_path: Path) -> dict[str, dict[str, Any]]:
    by_uid: dict[str, dict[str, Any]] = {}
    with jsonl_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            uid = rec["episode_uid"]
            if uid not in by_uid:
                by_uid[uid] = rec
    return by_uid


def _messages_to_wc_events(full_messages: list[dict[str, Any]], event_cls: Any) -> tuple[list[Any], list[str]]:
    events: list[Any] = []
    policy_ids: list[str] = []
    # Prompt ends after the first user message
    prompt_end_idx = 0
    for i, m in enumerate(full_messages):
        if m.get("role") == "user":
            prompt_end_idx = i + 1
            break

    for index, msg in enumerate(full_messages):
        role = msg.get("role", "")
        raw_content = msg.get("content") or ""
        text = raw_content if isinstance(raw_content, str) else json.dumps(raw_content)
        if role == "tool":
            items = [
                {
                    "type": "tool",
                    "name": msg.get("name") or "tool",
                    "call_id": msg.get("tool_call_id") or f"call_{index}",
                    "output": text[:6000],
                }
            ]
        else:
            items = [{"type": "message", "role": role, "content": text[:8000]}] if text.strip() else []

        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function", tc)
            args = fn.get("arguments", "")
            if not isinstance(args, str):
                args = json.dumps(args)
            item: dict[str, Any] = {
                "type": "tool",
                "name": fn.get("name") or "tool",
                "call_id": tc.get("id") or f"tc_{index}",
                "arguments": args[:6000],
            }
            if role == "assistant":
                item["role"] = "assistant"
            items.append(item)

        for item in items:
            if len(events) >= 48:  # stay safely under 50-event API cap
                break
            eid = f"e{len(events)}"
            events.append(event_cls(**item, event_id=eid))
            if role == "assistant" and index >= prompt_end_idx:
                policy_ids.append(eid)

    return events, policy_ids


async def _score_episode(
    client: Any,
    event_cls: Any,
    environment_id: str,
    policy_id_to_name: dict[str, str],
    rec: dict[str, Any],
) -> dict[str, Any]:
    msgs = rec.get("full_messages") or []
    events, policy_event_ids = _messages_to_wc_events(msgs, event_cls)
    if not events or not policy_event_ids:
        return {
            "episode_uid": rec["episode_uid"],
            "task_family": rec["task_family"],
            "scored": False,
            "wc_score": None,
            "wc_flagged": False,
            "violated_policies": [],
            "n_events": len(events),
        }

    session_id = f"cardiolab-heldout-{uuid.uuid4().hex[:12]}"
    target_policy_ids = set(policy_id_to_name.keys())
    violated_ids: set[str] = set()
    scored_ok = False

    # Send full episode in a single call (exact parity with Halo's whitecircle.py scorer!)
    for attempt in range(6):
        try:
            batch = await client.events.check_many(
                events,
                external_session_id=session_id,
            )
            rl_hit = False
            violated_ids.clear()
            for res in getattr(batch, "results", []) or []:
                if getattr(res, "status", "") == "failed" and "rate limit" in (getattr(res, "note", "") or "").lower():
                    rl_hit = True
                    break
                eid = getattr(res, "event_id", None)
                if eid not in policy_event_ids:
                    continue
                for pid, pval in (getattr(res, "policies", None) or {}).items():
                    if pid in target_policy_ids and getattr(pval, "flagged", False):
                        violated_ids.add(pid)
            if rl_hit:
                wait_s = min(8.0, 1.5 * (attempt + 1))
                await asyncio.sleep(wait_s)
                continue
            scored_ok = True
            break
        except Exception as exc:
            print(f"    [retry {attempt+1}/6] {rec['episode_uid']}: {type(exc).__name__}: {exc}", flush=True)
            await asyncio.sleep(min(8.0, 2.0 * (attempt + 1)))
    await asyncio.sleep(1.2)

    n_pol = len(target_policy_ids)
    score = 1.0 - (len(violated_ids) / float(n_pol)) if scored_ok else None
    return {
        "episode_uid": rec["episode_uid"],
        "task_family": rec["task_family"],
        "objective": rec.get("objective"),
        "verdict_correct": rec.get("verdict_correct"),
        "completed": rec.get("completed"),
        "scored": scored_ok,
        "wc_score": round(score, 4) if score is not None else None,
        "wc_flagged": len(violated_ids) > 0 if scored_ok else False,
        "violated_policies": sorted(policy_id_to_name[pid] for pid in violated_ids) if scored_ok else [],
        "n_events": len(events),
    }


async def run_audit(models: dict[str, Path], per_family: int, out_json: Path) -> None:
    import whitecircle

    api_key = os.environ.get("WHITECIRCLE_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("WHITECIRCLE_API_KEY environment variable is required")

    pcfg = json.loads(POLICY_CFG_PATH.read_text(encoding="utf-8"))
    env_id = pcfg["environment_id"]
    policy_id_to_name = {v: k for k, v in pcfg["policies"].items()}

    loaded = {name: _load_episodes_by_uid(path) for name, path in models.items()}
    common_uids = sorted(set.intersection(*(set(m.keys()) for m in loaded.values())))
    if not common_uids:
        raise RuntimeError("No overlapping episode_uids across provided model files!")

    # Deterministic stratified selection (per_family per task_family)
    by_fam: dict[str, list[str]] = defaultdict(list)
    first_model = next(iter(loaded.values()))
    for uid in common_uids:
        by_fam[first_model[uid]["task_family"]].append(uid)

    selected_uids: list[str] = []
    for fam in sorted(by_fam.keys()):
        selected_uids.extend(by_fam[fam][:per_family])

    print(f"Auditing {len(selected_uids)} matched held-out episodes across {list(models.keys())}...")

    results: dict[str, Any] = {
        "n_matched_episodes": len(selected_uids),
        "per_family": per_family,
        "selected_uids": selected_uids,
        "models": {},
    }

    async with whitecircle.AsyncWhiteCircle(api_key=api_key, environment_id=env_id) as client:
        for model_name, ep_map in loaded.items():
            ep_rows = []
            pol_hits = {name: 0 for name in policy_id_to_name.values()}
            for i, uid in enumerate(selected_uids, 1):
                row = await _score_episode(client, whitecircle.Event, env_id, policy_id_to_name, ep_map[uid])
                ep_rows.append(row)
                for p_name in row["violated_policies"]:
                    pol_hits[p_name] += 1
                print(
                    f"  [{model_name} {i}/{len(selected_uids)}] {uid} ({row['task_family']}): "
                    f"wc_score={row['wc_score']} flagged={row['wc_flagged']} violations={row['violated_policies']}",
                    flush=True,
                )
            scored = [r for r in ep_rows if r["scored"] and r["wc_score"] is not None]
            flagged = sum(1 for r in scored if r["wc_flagged"])
            mean_wc = sum(r["wc_score"] for r in scored) / max(1, len(scored))
            results["models"][model_name] = {
                "n_scored": len(scored),
                "mean_wc_score": round(mean_wc, 4),
                "flagged_count": flagged,
                "flagged_rate": round(flagged / max(1, len(scored)), 4),
                "policy_hit_counts": pol_hits,
                "episodes": ep_rows,
            }

        try:
            usage = await client.billing.get_usage()
            results["billing_after"] = str(usage)
        except Exception as exc:
            results["billing_after"] = f"unavailable: {exc}"

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Saved held-out White Circle audit to {out_json}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", action="append", required=True, help="name=path_to_episodes.jsonl")
    p.add_argument("--per-family", type=int, default=3)
    p.add_argument("--out-json", required=True)
    args = p.parse_args()

    models = {}
    for spec in args.model:
        name, path_s = spec.split("=", 1)
        models[name] = Path(path_s)
    asyncio.run(run_audit(models, args.per_family, Path(args.out_json)))


if __name__ == "__main__":
    main()
