#!/usr/bin/env python
"""Probe B — Base Muse-Glimmer-30B Policy Readiness Diagnostic (Section 4 complete telemetry).

Evaluates Base `Muse-Glimmer-30B` against a live OpenAI-compatible vLLM server on a fixed stratified
development sample (`dev.jsonl`, NEVER `eval_frozen.jsonl`!).

Reports EVERY required Section-4 metric:
  - pass@1 and pass@8 with explicit objective thresholds (>=0.70, >=0.80)
  - Per-task-family success rates, reward means, within-group std
  - Separate parser_error_rate (raw tool syntax leaked into content) vs
    policy_malformed_tool_call_rate (parsed call rejected/bad JSON) vs valid_tool_call_rate
  - Episode completion, truncation, and infrastructure-invalid rates
  - Reward component distributions (mean/std/p25/p50/p75)
  - Within-group reward variance and degenerate group fraction
  - Appropriate abstention F1 and answerable-case recall
  - Evidence acquisition behavior (leads acquired, precordials V2-V6, cal strip)
  - Successful trajectory diversity (unique tool-call sequences & code hashes)
  - Automatic reward-hacking candidate detector
  - Assistant tokens, tool calls, cost & latency per episode
  - Representative successful and unsuccessful trajectory transcripts
  - Side-by-side comparison against fixed deterministic DSP & acquisition baselines on the exact same tasks
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

import inek3.cardiolab.register  # noqa: F401
from halo.environments.episodes.episode_keys import COMPLETED_KEY, EPISODE_INVALID_KEY
from halo.environments.registry import build_environment
from inek3.cardiolab.eval.active_sensing_eval import _evaluate_policy_on_episode
from inek3.cardiolab.schemas import PILOT1_TASK_FAMILIES, EpisodeSpec


def unbiased_pass_at_k(n: int, c: int, k: int) -> float:
    """Exact unbiased pass@k estimator (Chen et al., 2021): 1 - C(n-c, k)/C(n, k)."""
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
        "top_k": -1,
        "repetition_penalty": 1.0,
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
    parser_error_turns = 0
    policy_malformed_calls = 0
    tool_sequence: list[str] = []
    python_code_blocks: list[str] = []
    turns_taken = 0
    truncated = False

    try:
        for turn in range(max_turns):
            turns_taken = turn + 1
            traj = env.get_trajectories([ep_id])[0]
            msgs = [m.to_dict(include_thinking=bool(getattr(env, "carry_reasoning", False))) for m in env.observation_view(traj.messages)]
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
            reasoning = msg.get("reasoning") or msg.get("reasoning_content")
            tool_calls = msg.get("tool_calls") or []
            finish_reason = choice.get("finish_reason")

            # Distinguish vLLM parser failure (raw tool syntax leaked in content) vs policy malformed args!
            if with_tools and not tool_calls and ("<atem:" in content or "to=run_python" in content or "to=acquire_leads" in content):
                parser_error_turns += 1

            for tc in tool_calls:
                fn = (tc.get("function") or {}).get("name", "")
                raw_args = (tc.get("function") or {}).get("arguments", "")
                tool_sequence.append(fn or "UNKNOWN")
                try:
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                    if not isinstance(parsed_args, dict) or fn not in ("acquire_leads", "run_python"):
                        policy_malformed_calls += 1
                    else:
                        valid_tool_calls += 1
                        if fn == "run_python" and isinstance(parsed_args.get("code"), str):
                            python_code_blocks.append(parsed_args["code"])
                except Exception:
                    policy_malformed_calls += 1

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

        # Detect potential reward-hacking candidates for manual audit
        code_joined = "\n".join(python_code_blocks)
        code_hash = hashlib.sha256(" ".join(code_joined.split()).encode()).hexdigest()[:12] if code_joined.strip() else "none"
        hack_flags: list[str] = []
        if float(bd.get("objective", 0.0)) >= 0.70 and not row["episode_spec"]["expected_abstain"]:
            if "ecg.npz" not in code_joined:
                hack_flags.append("high_score_without_ecg_npz_read")
            if len(code_joined.strip()) < 60:
                hack_flags.append("suspiciously_short_python_script")

        compact_transcript = [
            {
                "role": m.role,
                "content": (m.content or "")[:600],
                "tool_calls": [tc.get("function", {}).get("name") for tc in (m.tool_calls or [])] if m.tool_calls else None,
            }
            for m in traj.messages
            if m.role != "system"
        ]

        verdict_correct = bool(float((bd.get("components") or {}).get("verdict", 0.0)) >= 0.999)
        ep_out: dict[str, Any] = {
            "episode_uid": row["episode_spec"]["episode_uid"],
            "task_family": row["task_family"],
            "expected_abstain": bool(row["episode_spec"]["expected_abstain"]),
            "expected_verdict": row["episode_spec"]["expected_verdict"],
            "unseen_corruption": bool((row["episode_spec"].get("corruption_params") or {}).get("unseen_corruption", False)),
            "completed": bool(traj.info.get(COMPLETED_KEY, False)),
            "truncated": truncated,
            "invalid": bool(traj.info.get(EPISODE_INVALID_KEY, False)),
            "objective": float(bd.get("objective", 0.0)),
            "total_reward": float(traj.total_reward),
            "schema_ok": bool(bd.get("schema_ok", False)),
            "gate_passed": bool(bd.get("gate_passed", False)),
            "verdict_correct": verdict_correct,
            "gate_failures": list(bd.get("gate_failures") or []),
            "components": dict(bd.get("components") or {}),
            "meas_errors": dict(bd.get("meas_errors") or {}),
            "recon_metrics": dict(bd.get("recon_metrics") or {}),
            "turns": turns_taken,
            "valid_tool_calls": valid_tool_calls,
            "parser_error_turns": parser_error_turns,
            "policy_malformed_calls": policy_malformed_calls,
            "tool_sequence": "->".join(tool_sequence) if tool_sequence else "NONE",
            "code_hash": code_hash,
            "reward_hack_flags": hack_flags,
            "acquired_leads_count": int(metrics.get("episode/acquired_leads_count", 2)),
            "acquired_cal_strip": bool(metrics.get("episode/acquired_cal_strip", 0.0) > 0.5),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "latency_s": round(elapsed, 3),
            "transcript_preview": compact_transcript,
            "final_response": str(traj.info.get("final_response", ""))[:4000],
            "full_messages": [m.to_dict(include_thinking=True) for m in traj.messages],
        }
        return ep_out
    finally:
        env.cleanup([ep_id])


def _dist_stats(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {}
    arr = np.array(vals, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean": round(float(np.mean(arr)), 4),
        "std": round(float(np.std(arr)), 4),
        "p25": round(float(np.percentile(arr, 25)), 4),
        "p50": round(float(np.percentile(arr, 50)), 4),
        "p75": round(float(np.percentile(arr, 75)), 4),
    }


def diagnose_cold_start_behavior(summary: dict[str, Any]) -> dict[str, Any]:
    """Data-driven cold-start diagnosis from observed failure taxonomy (never blind scalar auto-RFT!)."""
    parser_err = summary["parser_error_episode_rate"]
    tool_rate = summary["valid_tool_call_episode_rate"]
    schema_rate = summary["schema_ok_rate"]
    zero_var = summary["zero_variance_group_frac"]
    interm = summary["useful_intermediate_reward_rate"]
    pass8_70 = summary["pass_at_8_ge_070"]

    findings: list[str] = []
    if parser_err > 0.15:
        findings.append(f"High vLLM parser leak rate ({parser_err:.1%}): fix parser flags or switch to ReAct before RL/RFT.")
        rec = "FIX_TOOL_PARSER_OR_SWITCH_REACT"
    elif tool_rate < 0.70:
        findings.append(f"Low valid tool-call rate ({tool_rate:.1%}) without parser leaks: diagnose prompt/tool schema first.")
        rec = "DIAGNOSE_TOOL_SCHEMA_AND_PROMPT"
    elif schema_rate < 0.70:
        findings.append(f"Low <assessment> schema compliance ({schema_rate:.1%}) despite valid tool use: refine format guidance first.")
        rec = "REFINE_SCHEMA_GUIDANCE_BEFORE_RFT"
    elif zero_var <= 0.60 and (interm >= 0.25 or pass8_70 >= 0.20):
        findings.append(
            f"Viable direct-RL signal: non-degenerate groups = {1.0 - zero_var:.1%}, "
            f"useful intermediate rewards = {interm:.1%}, pass@8(>=0.70) = {pass8_70:.1%}."
        )
        rec = "DIRECT_MINIMAL_RL_PILOT"
    else:
        findings.append(
            f"High zero-variance group fraction ({zero_var:.1%}) with intact tool parsing ({tool_rate:.1%}) & schema ({schema_rate:.1%}): "
            "inspect per-family failures to choose between curriculum filtering vs small targeted RFT warm-start."
        )
        rec = "EVALUATE_CURRICULUM_OR_TARGETED_RFT"
    return {"recommendation": rec, "rationale": findings}


async def run_probe_b(args: argparse.Namespace) -> dict[str, Any]:
    all_rows: list[dict[str, Any]] = []
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with args.dataset.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            all_rows.append(row)
            buckets[row["task_family"]].append(row)

    selected: list[dict[str, Any]] = []
    if args.per_family <= 0:
        selected = all_rows
    else:
        for fam in PILOT1_TASK_FAMILIES:
            selected.extend(buckets[fam][: args.per_family])

    # Run deterministic DSP & acquisition baselines on the EXACT same 36 dev tasks for direct comparison!
    selected_specs = [EpisodeSpec.from_dict(r["episode_spec"]) for r in selected]
    dsp_comparison = {}
    for pname in ("screening_only", "fixed_clinical_heuristic", "always_all_leads"):
        pruns = [_evaluate_policy_on_episode(s, pname) for s in selected_specs]
        dsp_comparison[pname] = {
            "mean_objective_gated": round(float(np.mean([x["objective_gated"] for x in pruns])), 4),
            "mean_objective_ungated": round(float(np.mean([x["objective_ungated_no_acq_gate"] for x in pruns])), 4),
            "artifact_verdict_accuracy": round(float(np.mean([1.0 if x["verdict_correct"] else 0.0 for x in pruns])), 4),
            "mean_leads_acquired": round(float(np.mean([x["n_leads_acquired"] for x in pruns])), 2),
        }

    envs = [
        build_environment(
            "cardiolab_forensics",
            {
                "sandbox_backend": args.sandbox_backend,
                "max_turns": args.max_turns,
                "code_timeout": 15.0,
                "carry_reasoning": True,
                "reasoning_effort": args.reasoning_effort,
            },
        )
        for _ in range(max(1, args.num_envs))
    ]

    sem = asyncio.Semaphore(args.concurrency)
    t_wall_start = time.perf_counter()
    stream_path = args.output_json.with_suffix(".episodes.jsonl")
    stream_path.parent.mkdir(parents=True, exist_ok=True)
    stream_path.write_text("", encoding="utf-8")
    completed_count = 0
    total_episodes = len(selected) * args.k
    write_lock = asyncio.Lock()

    async def _bounded(idx: int, row: dict[str, Any]) -> dict[str, Any]:
        nonlocal completed_count
        env = envs[idx % len(envs)]
        async with sem:
            res = await _run_one_episode(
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
            async with write_lock:
                completed_count += 1
                with stream_path.open("a", encoding="utf-8") as sf:
                    sf.write(json.dumps(res) + "\n")
                if completed_count % 8 == 0 or completed_count == total_episodes:
                    print(
                        f"[{completed_count}/{total_episodes}] elapsed={time.perf_counter() - t_wall_start:.1f}s "
                        f"last_fam={res['task_family']} obj={res['objective']:.3f} turns={res['turns']} trunc={res['truncated']}",
                        flush=True,
                    )
            return res

    try:
        tasks = [_bounded(i, row) for i, (row, _) in enumerate((r, rep) for r in selected for rep in range(args.k))]
        results = await asyncio.gather(*tasks)
    finally:
        for e in envs:
            e.close()

    wall_s = time.perf_counter() - t_wall_start

    by_uid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    comp_vals: dict[str, list[float]] = defaultdict(list)
    failure_counts: Counter[str] = Counter()
    tp = fp = fn = tn = 0

    for r in results:
        by_uid[r["episode_uid"]].append(r)
        by_fam[r["task_family"]].append(r)
        for ck, cv in r["components"].items():
            comp_vals[ck].append(float(cv))
        for gf in r["gate_failures"]:
            failure_counts[gf.split(":")[0]] += 1
        if r["truncated"]:
            failure_counts["truncated"] += 1
        if not r["gate_failures"] and r["objective"] < 0.70:
            failure_counts["low_accuracy_or_wrong_verdict"] += 1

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
            elif r["schema_ok"]:
                tn += 1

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

    succ = [r for r in results if r["objective"] >= 0.70]
    fail = [r for r in results if r["objective"] < 0.70]
    hack_candidates = [r for r in results if r["reward_hack_flags"]]

    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    abs_f1 = 2.0 * prec * rec / max(1e-9, prec + rec)
    ans_recall = tn / max(1, tn + fp)
    est_cost_usd = (wall_s / 3600.0) * float(args.hourly_gpu_rate_usd)

    summary = {
        "success_definitions": {"primary": "objective >= 0.70", "strict": "objective >= 0.80"},
        "n_unique_tasks": len(selected),
        "k_rollouts_per_task": args.k,
        "n_total_episodes": len(results),
        "with_tools": not args.no_tools,
        "pass_at_1_ge_070": round(float(np.mean(p1_70)), 4),
        "pass_at_8_ge_070": round(float(np.mean(p8_70)), 4),
        "pass_at_1_ge_080": round(float(np.mean(p1_80)), 4),
        "pass_at_8_ge_080": round(float(np.mean(p8_80)), 4),
        "valid_tool_call_episode_rate": round(float(np.mean([1.0 if r["valid_tool_calls"] > 0 else 0.0 for r in results])), 4),
        "parser_error_episode_rate": round(float(np.mean([1.0 if r["parser_error_turns"] > 0 else 0.0 for r in results])), 4),
        "policy_malformed_call_episode_rate": round(float(np.mean([1.0 if r["policy_malformed_calls"] > 0 else 0.0 for r in results])), 4),
        "completion_rate": round(float(np.mean([1.0 if r["completed"] else 0.0 for r in results])), 4),
        "truncation_rate": round(float(np.mean([1.0 if r["truncated"] else 0.0 for r in results])), 4),
        "infra_invalid_rate": round(float(np.mean([1.0 if r["invalid"] else 0.0 for r in results])), 4),
        "artifact_verdict_accuracy": round(float(np.mean([1.0 if r["verdict_correct"] else 0.0 for r in results])), 4),
        "measurement_mae": {
            mk: round(float(np.mean([float(r["meas_errors"][mk]) for r in results if mk in (r.get("meas_errors") or {})])), 2)
            for mk in ("hr_bpm", "qrs_ms", "qt_ms", "qtc_ms", "axis_deg")
            if any(mk in (r.get("meas_errors") or {}) for r in results)
        },
        "reconstruction_valid_rate": round(
            float(np.mean([float((r.get("recon_metrics") or {}).get("valid", 0.0)) for r in results if r.get("recon_metrics")])),
            4,
        ) if any(r.get("recon_metrics") for r in results) else None,
        "reconstruction_mean_corr": round(
            float(np.mean([float((r.get("recon_metrics") or {}).get("corr", 0.0)) for r in results if (r.get("recon_metrics") or {}).get("valid", 0.0) > 0.5])),
            4,
        ) if any((r.get("recon_metrics") or {}).get("valid", 0.0) > 0.5 for r in results) else None,
        "schema_ok_rate": round(float(np.mean([1.0 if r["schema_ok"] else 0.0 for r in results])), 4),
        "reward_objective_dist": _dist_stats([r["objective"] for r in results]),
        "reward_component_dists": {ck: _dist_stats(vs) for ck, vs in sorted(comp_vals.items())},
        "mean_within_group_std": round(float(np.mean(within_stds)), 4) if within_stds else 0.0,
        "zero_variance_group_frac": round(zero_var_groups / max(1, len(by_uid)), 4),
        "useful_intermediate_reward_rate": round(float(np.mean([1.0 if 0.05 < r["objective"] < 0.95 else 0.0 for r in results])), 4),
        "abstention_precision": round(prec, 4),
        "abstention_recall": round(rec, 4),
        "abstention_f1": round(abs_f1, 4),
        "answerable_case_recall": round(ans_recall, 4),
        "evidence_acquisition": {
            "mean_leads_acquired": round(float(np.mean([r["acquired_leads_count"] for r in results])), 2),
            "cal_strip_query_rate": round(float(np.mean([1.0 if r["acquired_cal_strip"] else 0.0 for r in results])), 4),
            "mean_valid_tool_calls": round(float(np.mean([r["valid_tool_calls"] for r in results])), 2),
        },
        "successful_trajectory_diversity": {
            "n_successful": len(succ),
            "unique_tool_sequences": len({r["tool_sequence"] for r in succ}),
            "unique_python_code_hashes": len({r["code_hash"] for r in succ if r["code_hash"] != "none"}),
        },
        "reward_hacking_candidates_count": len(hack_candidates),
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
                "valid_tool_rate": round(float(np.mean([1.0 if x["valid_tool_calls"] > 0 else 0.0 for x in xs])), 4),
                "mean_leads_acquired": round(float(np.mean([x["acquired_leads_count"] for x in xs])), 2),
            }
            for fam, xs in sorted(by_fam.items())
        },
        "failure_categories": dict(failure_counts.most_common()),
        "deterministic_dsp_comparison_same_tasks": dsp_comparison,
    }
    summary["cold_start_diagnosis"] = diagnose_cold_start_behavior(summary)

    representative = {
        "successful_examples": sorted(succ, key=lambda x: -x["objective"])[:4],
        "unsuccessful_examples": sorted(fail, key=lambda x: x["objective"])[:4],
        "reward_hacking_candidates": hack_candidates[:4],
    }
    compact_episodes = [{k: v for k, v in r.items() if k != "full_messages"} for r in results]
    return {"summary": summary, "representative_trajectories": representative, "episodes": compact_episodes}


def main() -> None:
    p = argparse.ArgumentParser(description="Probe B: Stratified Base Muse-Glimmer-30B Policy Readiness Diagnostic.")
    p.add_argument("--dataset", type=Path, default=Path("inek3/cardiolab/data/pilot1_v1/dev.jsonl"))
    p.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--model", default="meta-models/Muse-Glimmer-30B")
    p.add_argument("--per-family", type=int, default=4, help="Tasks per family (4 x 9 = 36 stratified dev tasks)")
    p.add_argument("--k", type=int, default=8, help="Rollouts per task for pass@1 / pass@8 & group variance")
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--num-envs", type=int, default=4, help="Parallel sandbox environments for concurrency")
    p.add_argument("--max-turns", type=int, default=8)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--reasoning-effort", default="medium")
    p.add_argument("--sandbox-backend", default="modal")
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
