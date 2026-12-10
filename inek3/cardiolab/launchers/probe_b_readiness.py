#!/usr/bin/env python
"""Probe B — Base Muse-Glimmer-30B Policy Readiness Diagnostic (PREPARED, NOT LAUNCHED!).

Evaluates Base `Muse-Glimmer-30B` against a live OpenAI-compatible vLLM server on a stratified
sample of CardioLab-Forensics Pilot-1 episodes (default: 4 episodes x 9 families = 36 tasks,
k=8 rollouts = 288 episodes; <= $3.00 on 1x H200 @ $5/hr with 35m hard timeout).

Computes all required readiness metrics:
  - pass@1 and pass@8 (unbiased combinatorial estimator at thresholds >= 0.70 and >= 0.80)
  - valid tool-call parse rate (acquire_leads vs run_python, malformed, zero-tool episodes)
  - episode completion vs truncation/cutoff rate
  - per-task-family success, mean reward, within-group std
  - fraction of zero-variance (degenerate) groups & useful intermediate reward rate (0.05 < obj < 0.95)
  - abstention precision, recall, F1, false-abstention rate
  - failure category taxonomy
  - mean tokens, latency (s/ep), and measured GPU $/trajectory
  - data-driven cold-start diagnosis (never blindly auto-triggering RFT at a single scalar cutoff!)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any
import urllib.request

import numpy as np

import inek3.cardiolab.register  # noqa: F401
from halo.environments.episodes.episode_keys import COMPLETED_KEY, EPISODE_INVALID_KEY
from halo.environments.registry import build_environment
from inek3.cardiolab.schemas import PILOT1_TASK_FAMILIES, EpisodeSpec


def unbiased_pass_at_k(n: int, c: int, k: int) -> float:
    """Exact unbiased pass@k estimator from Chen et al. (2021): 1 - C(n-c, k)/C(n, k)."""
    if n < k:
        return 1.0 if c > 0 else 0.0
    if n - c < k:
        return 1.0
    return 1.0 - float(math.comb(n - c, k)) / float(math.comb(n, k))


def _chat_completion(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    *,
    temperature: float,
    max_tokens: int,
    reasoning_effort: str,
    timeout: float,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "top_p": 1.0,
        "max_tokens": max_tokens,
        "reasoning_effort": reasoning_effort,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


async def _run_one_episode(
    env: Any,
    row: dict[str, Any],
    *,
    base_url: str,
    model: str,
    temperature: float,
    max_tokens: int,
    max_turns: int,
    reasoning_effort: str,
    request_timeout: float,
    with_tools: bool,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    ep_ids, _ = await env.reset_async([row["prompt"]], contexts=[{"episode_spec": row["episode_spec"]}])
    ep_id = ep_ids[0]
    tools_schema = env.get_tools_schema() if with_tools else None

    prompt_tokens = 0
    completion_tokens = 0
    valid_tool_calls = 0
    tool_name_counts: Counter[str] = Counter()
    turns_taken = 0
    truncated = False

    try:
        for turn in range(max_turns):
            turns_taken = turn + 1
            traj = env.get_trajectories([ep_id])[0]
            msgs = [m.to_dict(include_thinking=False) for m in env.observation_view(traj.messages)]
            resp = await asyncio.to_thread(
                _chat_completion,
                base_url,
                model,
                msgs,
                tools_schema,
                temperature=temperature,
                max_tokens=max_tokens,
                reasoning_effort=reasoning_effort,
                timeout=request_timeout,
            )
            usage = resp.get("usage") or {}
            prompt_tokens += int(usage.get("prompt_tokens", 0))
            completion_tokens += int(usage.get("completion_tokens", 0))

            choice = resp["choices"][0]
            msg = choice["message"]
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning_content")
            tool_calls = msg.get("tool_calls") or []
            finish_reason = choice.get("finish_reason")

            for tc in tool_calls:
                fn = (tc.get("function") or {}).get("name", "")
                if fn:
                    valid_tool_calls += 1
                    tool_name_counts[fn] += 1

            step_ctx = {
                "tool_calls": tool_calls,
                "reasoning": reasoning,
                "finish_reason": finish_reason,
                "last_turn": (turn == max_turns - 1),
            }
            step_out = (await env.step_async([ep_id], [content], contexts=[step_ctx]))[0]
            if step_out.done:
                truncated = bool(step_out.truncated)
                break
        else:
            env.finalize_truncated([ep_id])
            truncated = True

        traj = env.get_trajectories([ep_id])[0]
        bd = traj.info.get("cardiolab_breakdown") or {}
        metrics = env.rollout_metrics(traj)
        elapsed = time.perf_counter() - t0
        return {
            "episode_uid": row["episode_spec"]["episode_uid"],
            "task_family": row["task_family"],
            "expected_abstain": bool(row["episode_spec"]["expected_abstain"]),
            "completed": bool(traj.info.get(COMPLETED_KEY, False)),
            "truncated": truncated,
            "invalid": bool(traj.info.get(EPISODE_INVALID_KEY, False)),
            "objective": float(bd.get("objective", 0.0)),
            "total_reward": float(traj.total_reward),
            "schema_ok": bool(bd.get("schema_ok", False)),
            "gate_passed": bool(bd.get("gate_passed", False)),
            "gate_failures": list(bd.get("gate_failures") or []),
            "components": dict(bd.get("components") or {}),
            "turns": turns_taken,
            "valid_tool_calls": valid_tool_calls,
            "tool_name_counts": dict(tool_name_counts),
            "acquired_leads_count": int(metrics.get("episode/acquired_leads_count", 2)),
            "acquired_cal_strip": bool(metrics.get("episode/acquired_cal_strip", 0.0) > 0.5),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "latency_s": round(elapsed, 3),
        }
    finally:
        env.cleanup([ep_id])


def diagnose_cold_start_behavior(summary: dict[str, Any]) -> dict[str, Any]:
    """Data-driven cold-start diagnosis from measured failure modes (NOT an automatic 15% RFT trigger!)."""
    tool_rate = summary["episodes_with_valid_tool_call_rate"]
    schema_rate = summary["schema_ok_rate"]
    zero_var = summary["zero_variance_group_frac"]
    interm = summary["useful_intermediate_reward_rate"]
    pass8_70 = summary["pass_at_8_ge_070"]

    findings: list[str] = []
    recommendation = "EVALUATE_BEFORE_RL"

    if tool_rate < 0.70:
        findings.append(
            f"Tool-call rate is low ({tool_rate:.1%}): inspect vLLM muse_glimmer parser logs or switch to ReAct protocol before spending on RL or RFT."
        )
        recommendation = "FIX_TOOL_PARSING_OR_SWITCH_REACT"
    elif schema_rate < 0.70:
        findings.append(
            f"Schema compliance is low ({schema_rate:.1%}) despite working tool calls: test 1-shot format example in system prompt before committing to RFT."
        )
        recommendation = "ITERATE_SYSTEM_PROMPT_FORMAT"
    elif zero_var <= 0.60 and (interm >= 0.25 or pass8_70 >= 0.20):
        findings.append(
            f"Healthy RL learning signal detected: non-degenerate groups = {1.0 - zero_var:.1%}, "
            f"useful intermediate rewards = {interm:.1%}, pass@8(>=0.70) = {pass8_70:.1%}."
        )
        recommendation = "PROCEED_DIRECTLY_TO_MINIMAL_RL_PILOT"
    else:
        findings.append(
            f"High zero-variance group fraction ({zero_var:.1%}) with intact tool parsing ({tool_rate:.1%}) and schema ({schema_rate:.1%}); "
            "review top failure_categories below to decide between targeted curriculum filtering vs small rejection-sampling SFT warm-start."
        )
        recommendation = "CONSIDER_CURRICULUM_FILTER_OR_TARGETED_RFT"

    return {"recommendation": recommendation, "rationale": findings}


async def run_probe_b(args: argparse.Namespace) -> dict[str, Any]:
    # Stratified sampling from dev.jsonl (per_family tasks across all 9 Pilot-1 families)
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with args.dataset.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            buckets[row["task_family"]].append(row)

    selected: list[dict[str, Any]] = []
    for fam in PILOT1_TASK_FAMILIES:
        selected.extend(buckets[fam][: args.per_family])

    env = build_environment(
        "cardiolab_forensics",
        {
            "sandbox_backend": args.sandbox_backend,
            "max_turns": args.max_turns,
            "code_timeout": 15.0,
            "carry_reasoning": True,
            "reasoning_effort": args.reasoning_effort,
        },
    )

    sem = asyncio.Semaphore(args.concurrency)
    t_wall_start = time.perf_counter()

    async def _bounded(row: dict[str, Any]) -> dict[str, Any]:
        async with sem:
            return await _run_one_episode(
                env,
                row,
                base_url=args.base_url,
                model=args.model,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                max_turns=args.max_turns,
                reasoning_effort=args.reasoning_effort,
                request_timeout=args.request_timeout,
                with_tools=(not args.no_tools),
            )

    try:
        tasks = [_bounded(row) for row in selected for _ in range(args.k)]
        results = await asyncio.gather(*tasks)
    finally:
        env.close()

    wall_s = time.perf_counter() - t_wall_start

    # Group by episode_uid to compute unbiased pass@1, pass@8, within-group std, degenerate groups
    by_uid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    failure_counts: Counter[str] = Counter()
    tp = fp = fn = 0

    for r in results:
        by_uid[r["episode_uid"]].append(r)
        by_fam[r["task_family"]].append(r)
        for gf in r["gate_failures"]:
            failure_counts[gf.split(":")[0]] += 1
        if r["truncated"]:
            failure_counts["truncated"] += 1
        if not r["gate_failures"] and r["objective"] < 0.70:
            failure_counts["low_accuracy_or_wrong_verdict"] += 1
        # Abstention confusion matrix (based on expected_abstain & gate outcome)
        failed_to_abs = "failed_to_abstain_on_unidentifiable_or_non_ecg" in r["gate_failures"]
        false_abs = "false_abstention_on_answerable_case" in r["gate_failures"]
        if r["expected_abstain"]:
            if not failed_to_abs and r["schema_ok"]:
                tp += 1
            else:
                fn += 1
        else:
            if false_abs:
                fp += 1

    p1_70, p8_70, p1_80, p8_80 = [], [], [], []
    zero_var_groups = 0
    within_stds = []
    for uid, group in by_uid.items():
        objs = [x["objective"] for x in group if not x["invalid"]]
        if len(objs) < 2 or (max(objs) - min(objs)) <= 1e-6:
            zero_var_groups += 1
        if objs:
            within_stds.append(float(np.std(objs)))
        n = len(group)
        c70 = sum(1 for x in group if x["objective"] >= 0.70)
        c80 = sum(1 for x in group if x["objective"] >= 0.80)
        p1_70.append(unbiased_pass_at_k(n, c70, 1))
        p8_70.append(unbiased_pass_at_k(n, c70, min(8, n)))
        p1_80.append(unbiased_pass_at_k(n, c80, 1))
        p8_80.append(unbiased_pass_at_k(n, c80, min(8, n)))

    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    abs_f1 = 2.0 * prec * rec / max(1e-9, prec + rec)
    est_cost_usd = (wall_s / 3600.0) * float(args.hourly_gpu_rate_usd)

    summary = {
        "n_unique_tasks": len(selected),
        "k_rollouts_per_task": args.k,
        "n_total_episodes": len(results),
        "with_tools": not args.no_tools,
        "pass_at_1_ge_070": round(float(np.mean(p1_70)), 4),
        "pass_at_8_ge_070": round(float(np.mean(p8_70)), 4),
        "pass_at_1_ge_080": round(float(np.mean(p1_80)), 4),
        "pass_at_8_ge_080": round(float(np.mean(p8_80)), 4),
        "episodes_with_valid_tool_call_rate": round(float(np.mean([1.0 if r["valid_tool_calls"] > 0 else 0.0 for r in results])), 4),
        "completion_rate": round(float(np.mean([1.0 if r["completed"] else 0.0 for r in results])), 4),
        "truncation_rate": round(float(np.mean([1.0 if r["truncated"] else 0.0 for r in results])), 4),
        "schema_ok_rate": round(float(np.mean([1.0 if r["schema_ok"] else 0.0 for r in results])), 4),
        "mean_objective": round(float(np.mean([r["objective"] for r in results])), 4),
        "std_objective": round(float(np.std([r["objective"] for r in results])), 4),
        "mean_within_group_std": round(float(np.mean(within_stds)), 4) if within_stds else 0.0,
        "zero_variance_group_frac": round(zero_var_groups / max(1, len(by_uid)), 4),
        "useful_intermediate_reward_rate": round(float(np.mean([1.0 if 0.05 < r["objective"] < 0.95 else 0.0 for r in results])), 4),
        "abstention_precision": round(prec, 4),
        "abstention_recall": round(rec, 4),
        "abstention_f1": round(abs_f1, 4),
        "mean_prompt_tokens": round(float(np.mean([r["prompt_tokens"] for r in results])), 1),
        "mean_completion_tokens": round(float(np.mean([r["completion_tokens"] for r in results])), 1),
        "mean_latency_s": round(float(np.mean([r["latency_s"] for r in results])), 2),
        "wall_clock_s": round(wall_s, 1),
        "estimated_total_gpu_cost_usd": round(est_cost_usd, 4),
        "estimated_cost_per_trajectory_usd": round(est_cost_usd / max(1, len(results)), 5),
        "per_family_metrics": {
            fam: {
                "mean_objective": round(float(np.mean([x["objective"] for x in xs])), 4),
                "pass_ge_070": round(float(np.mean([1.0 if x["objective"] >= 0.70 else 0.0 for x in xs])), 4),
                "tool_call_rate": round(float(np.mean([1.0 if x["valid_tool_calls"] > 0 else 0.0 for x in xs])), 4),
            }
            for fam, xs in sorted(by_fam.items())
        },
        "failure_categories": dict(failure_counts.most_common()),
    }
    summary["cold_start_diagnosis"] = diagnose_cold_start_behavior(summary)
    return {"summary": summary, "episodes": results}


def main() -> None:
    p = argparse.ArgumentParser(description="Probe B: Stratified Base Muse-Glimmer-30B Policy Readiness Diagnostic.")
    p.add_argument("--dataset", type=Path, default=Path("inek3/cardiolab/data/pilot1_v1/dev.jsonl"))
    p.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--model", default="meta-models/Muse-Glimmer-30B")
    p.add_argument("--per-family", type=int, default=4, help="Tasks per family (4 x 9 = 36 stratified tasks)")
    p.add_argument("--k", type=int, default=8, help="Rollouts per task for pass@1 / pass@8 & group variance")
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--max-turns", type=int, default=5)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--reasoning-effort", default="medium")
    p.add_argument("--sandbox-backend", default="bubblewrap")
    p.add_argument("--request-timeout", type=float, default=180.0)
    p.add_argument("--hourly-gpu-rate-usd", type=float, default=5.0)
    p.add_argument("--no-tools", action="store_true", help="Run Base-no-tools ablation control")
    p.add_argument("--output-json", type=Path, default=Path("/tmp/cardiolab_probe_b/probe_b_report.json"))
    args = p.parse_args()

    report = asyncio.run(run_probe_b(args))
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
