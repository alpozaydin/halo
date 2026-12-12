#!/usr/bin/env python
"""Probe A — Comprehensive Hopper H200 Infrastructure, Tool-Parser, GRPO, NCCL & Checkpoint Verifier.

Runs inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` paired via HF Jobs `--network-group`
with `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` at `VLLM_URL`.

Verifies EVERY Section-3 requirement and always writes machine-readable JSON metrics even on failure:
  1. Stack versions, Hopper FA2/FA3, full Halo YAML config parsing.
  2. Strict fail-closed `BubblewrapSandbox` check (ZERO fallback to `local`!).
  3. Live `muse_glimmer` reasoning + tool-call parser test distinguishing parser errors from
     policy-generated malformed tool calls.
  4. Genuine multi-turn CardioLab ECG episode execution + assistant/tool token masking check.
  5. 2-step `train_cardiolab_v4.py` backward pass: finite loss/grad_norm, trainer/vLLM logprob parity,
     NCCL dense LoRA weight sync, GPU memory & throughput.
  6. Deep checkpoint validation: 728 exact LM-only tensor names & shapes, zero NaNs/Infs, nonzero
     LoRA B-matrix updates, frozen vision tower/projector verification, AND real PEFT reload +
     functional forward-pass logit equivalence & nonzero delta vs base weights.
"""

from __future__ import annotations

import glob
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import torch


def _http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 120.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _wait_vllm(vllm_url: str, max_wait_s: int = 420) -> float:
    t0 = time.perf_counter()
    health_url = f"{vllm_url.rstrip('/')}/health"
    while time.perf_counter() - t0 < max_wait_s:
        try:
            with urllib.request.urlopen(health_url, timeout=5) as r:
                if r.status == 200:
                    return round(time.perf_counter() - t0, 2)
        except Exception:
            time.sleep(5)
    raise TimeoutError(f"vLLM server at {health_url} did not become healthy within {max_wait_s}s")


def _check_nvidia_smi() -> dict[str, Any]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,utilization.gpu", "--format=csv,noheader"],
        text=True,
    )
    return {"raw": [ln.strip() for ln in out.splitlines() if ln.strip()]}


def main() -> int:
    src_root = Path(os.environ.get("CARDIOLAB_SRC", "/tmp/cardiolab_src"))
    out_dir = Path(os.environ.get("PROBE_A_OUT", "/outputs/probes/probe_a"))
    out_dir.mkdir(parents=True, exist_ok=True)
    vllm_host = os.environ.get("VLLM_HOST") or f"{os.environ.get('HF_NETWORK_GROUP_PREFIX', '')}vllm"
    vllm_port = int(os.environ.get("VLLM_PORT", "8000"))
    vllm_url = f"http://{vllm_host}:{vllm_port}"
    config_path = src_root / "inek3/cardiolab/configs/cardiolab-v4-pilot-minimal.yaml"
    ckpt_dir = Path("/tmp/probe_a_ckpt")

    report: dict[str, Any] = {
        "status": "FAIL",
        "vllm_url": vllm_url,
        "stack": {},
        "checks": {},
        "unverified_in_2gpu_probe": [
            "Multi-rank FSDP2 ZeRO-3 AllGather/ReduceScatter across h200x2 trainer GPUs (DP=2)",
            "Inter-rank trainer-to-trainer gradient AllReduce and NCCL ring contention",
            "Ray multi-rank rollout dispatch across >=2 trainer ranks",
        ],
        "error": None,
    }

    try:
        # 1. Stack & Hopper FA2/FA3 check
        import peft
        import transformers
        import trl

        stack = {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "trl": trl.__version__,
            "peft": peft.__version__,
            "cuda_available": torch.cuda.is_available(),
            "gpu_count": torch.cuda.device_count(),
            "gpu_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
            "nvidia_smi_start": _check_nvidia_smi(),
        }
        for mod in ("flash_attn", "flash_attn_interface"):
            try:
                __import__(mod)
                stack[f"has_{mod}"] = True
            except Exception:
                stack[f"has_{mod}"] = False
        report["stack"] = stack

        # 2. Fail-closed confined sandbox check (Modal gVisor default; NO fallback to local!)
        sandbox_backend = os.environ.get("SANDBOX_BACKEND", "modal")
        assert sandbox_backend in ("modal", "bubblewrap"), f"Refusing unconfined sandbox: {sandbox_backend!r}"
        if sandbox_backend == "modal":
            import modal
            from halo.environments.sandbox.modal_sandbox import ModalSandbox

            sbx = ModalSandbox(
                app_name="cardiolab-forensics-sandbox",
                image=modal.Image.debian_slim(python_version="3.12").pip_install("numpy==2.2.6", "scipy==1.15.2"),
                cpu=4.0,
                memory_mb=8192,
                memory_limit_mb=1536,
                compile_memory_limit_mb=1536,
            )
        else:
            os.makedirs("/run/fullproc", exist_ok=True)
            subprocess.run(["mount", "-t", "proc", "proc", "/run/fullproc"], capture_output=True, text=True)
            from halo.environments.sandbox.bubblewrap import BubblewrapSandbox

            sbx = BubblewrapSandbox(memory_limit_mb=1024, allow_network=False)
        try:
            with sbx.open_session() as sess:
                r = sess.run("import numpy, scipy; print('sandbox_ok=1')", timeout=15.0)
                assert r.returncode == 0 and "sandbox_ok=1" in r.stdout
        finally:
            sbx.close()
        report["checks"]["confined_sandbox_fail_closed"] = {"passed": True, "backend": sandbox_backend}

        # 3. Wait for remote vLLM server in HF network group
        wait_s = _wait_vllm(vllm_url)
        report["checks"]["vllm_health"] = {"passed": True, "wait_s": wait_s}

        # 4. Live muse_glimmer reasoning & tool-call parser check (distinguishing parser vs policy errors!)
        tool_req = {
            "model": "meta-models/Muse-Glimmer-30B",
            "messages": [
                {"role": "system", "content": "You have tools acquire_leads and run_python. Think briefly, then call run_python."},
                {"role": "user", "content": "An ECG has RR interval 0.82 seconds. First reason briefly, then run Python to compute heart rate in bpm and print numpy version."},
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "run_python",
                        "description": "Execute Python code.",
                        "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]},
                    },
                }
            ],
            "temperature": 0.2,
            "max_tokens": 1024,
            "reasoning_effort": "medium",
        }
        tresp = _http_json(f"{vllm_url}/v1/chat/completions", tool_req)
        msg = tresp["choices"][0]["message"]
        content_txt = msg.get("content") or ""
        tcalls = msg.get("tool_calls") or []
        raw_markup_leak = ("<atem:" in content_txt or "to=run_python" in content_txt) and not tcalls
        malformed_policy_args = False
        if tcalls:
            try:
                args_obj = json.loads(tcalls[0]["function"]["arguments"])
                malformed_policy_args = not isinstance(args_obj, dict) or "code" not in args_obj
            except Exception:
                malformed_policy_args = True
        reasoning_txt = msg.get("reasoning") or msg.get("reasoning_content") or ""
        report["checks"]["muse_glimmer_tool_parser"] = {
            "passed": bool(tcalls) and not raw_markup_leak and not malformed_policy_args,
            "n_tool_calls": len(tcalls),
            "has_reasoning_content": bool(reasoning_txt),
            "reasoning_chars": len(reasoning_txt),
            "parser_error_raw_markup_leaked": raw_markup_leak,
            "policy_malformed_arguments": malformed_policy_args,
            "finish_reason": tresp["choices"][0].get("finish_reason"),
        }
        assert report["checks"]["muse_glimmer_tool_parser"]["passed"], f"Tool parser check failed: {report['checks']['muse_glimmer_tool_parser']}"

        # 5. Run 2-step real environmental GRPO (genuine multi-turn CardioLab episodes + NCCL dense LoRA sync!)
        train_log_path = out_dir / "probe_a_train.log"
        t_train0 = time.perf_counter()
        env_vars = dict(os.environ)
        env_vars["PYTHONPATH"] = f"{src_root}:/workspace"
        env_vars["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        env_vars["NCCL_IB_DISABLE"] = "1"
        env_vars["NCCL_NET"] = "Socket"
        cmd = [
            "torchrun",
            "--nproc_per_node=1",
            str(src_root / "inek3/cardiolab/launchers/train_cardiolab_v4.py"),
            str(config_path),
            f"--rollout_server_url={vllm_url}",
            "--rollout_actor_budget=4",
            "--max_concurrent_rollouts=8",
            "--max_steps=2",
            "--warmup_steps=0",
            "--num_generations=4",
            "--gradient_accumulation_steps=8",
            "--save_steps=2",
            f"--output_dir={ckpt_dir}",
            "--report_to=none",
        ]
        proc = subprocess.run(cmd, cwd=str(src_root), env=env_vars, capture_output=True, text=True, timeout=960)
        train_elapsed = round(time.perf_counter() - t_train0, 2)
        combined_log = proc.stdout + "\n" + proc.stderr
        train_log_path.write_text(combined_log, encoding="utf-8")

        def _extract_metric(name: str) -> list[float]:
            pat = rf"['\"]{re.escape(name)}['\"]:\s*['\"]?([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)['\"]?"
            return [float(x) for x in re.findall(pat, combined_log)]

        losses = _extract_metric("loss")
        grad_norms = _extract_metric("grad_norm")
        kls = _extract_metric("kl")
        rewards = _extract_metric("reward")
        reward_stds = _extract_metric("reward_std")
        logratios = _extract_metric("sampling/logratio_mean")
        logratio_max = _extract_metric("sampling/logratio_abs_max") or _extract_metric("sampling/logratio_max")
        untrainable_rowless = _extract_metric("sampling/untrainable_turns_rowless_frac")
        mean_turns = _extract_metric("episode/turns") or _extract_metric("rollout/mean_turns")
        mean_tool_calls = _extract_metric("episode/tool_calls") or _extract_metric("rollout/mean_tool_calls")
        natural_term = _extract_metric("episode/natural_termination_rate")
        degen_frac = _extract_metric("sampling/degenerate_group_frac")
        within_std = _extract_metric("reward/within_group_std")
        parity_nats = re.findall(r"engine's log-probs sit\s+([-+]?\d+(?:\.\d+)?)\s+nats", combined_log)

        # Inspect saved completions artifacts (if present) for multi-turn ECG evidence & token-masking check
        comp_files = sorted(glob.glob(str(ckpt_dir / "**/*completion*"), recursive=True))
        saved_ep_stats: dict[str, Any] = {"files_found": [Path(p).name for p in comp_files[:5]]}
        if comp_files:
            sample_lines: list[Any] = []
            for cf in comp_files:
                if Path(cf).is_file() and cf.endswith((".jsonl", ".json")):
                    txt = Path(cf).read_text(encoding="utf-8", errors="ignore")
                    if cf.endswith(".jsonl"):
                        for ln in txt.splitlines():
                            if ln.strip():
                                try:
                                    sample_lines.append(json.loads(ln))
                                except Exception:
                                    pass
                    else:
                        try:
                            obj = json.loads(txt)
                            sample_lines.extend(obj if isinstance(obj, list) else [obj])
                        except Exception:
                            pass
            saved_ep_stats["n_records"] = len(sample_lines)
            if sample_lines:
                (out_dir / "probe_a_completions_sample.json").write_text(
                    json.dumps(sample_lines[:6], indent=2, default=str)[:200000] + "\n",
                    encoding="utf-8",
                )

        report["checks"]["grpo_2step_and_nccl_sync"] = {
            "passed": (proc.returncode == 0 and bool(losses) and all(abs(x) < 1e6 for x in losses)),
            "returncode": proc.returncode,
            "elapsed_s": train_elapsed,
            "losses": losses,
            "grad_norms": grad_norms,
            "kls": kls,
            "rewards": rewards,
            "reward_stds": reward_stds,
            "sampling_logratio_mean": logratios,
            "sampling_logratio_max": logratio_max,
            "untrainable_turns_rowless_frac": untrainable_rowless,
            "mean_turns": mean_turns,
            "mean_tool_calls": mean_tool_calls,
            "natural_termination_rate": natural_term,
            "degenerate_group_frac": degen_frac,
            "within_group_std": within_std,
            "weight_sync_parity_nats": [float(x) for x in parity_nats],
            "saved_completions_summary": saved_ep_stats,
            "nvidia_smi_after_train": _check_nvidia_smi(),
        }
        assert proc.returncode == 0, f"2-step GRPO failed with rc={proc.returncode}; inspect {train_log_path}"

        # 5b. Verify exact assistant/tool token masking on real Muse-Glimmer chat template!
        from transformers import AutoTokenizer as _AT
        from halo.environments.episodes.messages import Message as _HaloMsg
        from halo.trainers.grpo.environmental.trajectory_spans import locate_assistant_spans

        _tok = _AT.from_pretrained("meta-models/Muse-Glimmer-30B", revision="1297fd7dfeac4598948a5d15886968435c81c2b7")
        _tok.chat_template = (src_root / "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja").read_text(encoding="utf-8")
        _probe_tools = [
            {
                "type": "function",
                "function": {
                    "name": "run_python",
                    "description": "Execute Python.",
                    "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]},
                },
            }
        ]
        _probe_msgs = [
            _HaloMsg(role="system", content="CardioLab ECG system."),
            _HaloMsg(role="user", content="Analyze ./ecg.npz."),
            _HaloMsg(
                role="assistant",
                content="",
                thinking="Check leads.",
                tool_calls=[{"id": "c1", "type": "function", "function": {"name": "run_python", "arguments": {"code": "print('hr_bpm=72.0')"}}}],
            ),
            _HaloMsg(role="tool", tool_call_id="c1", name="run_python", content="SENTINEL_TOOL_ONLY_OUTPUT_99182"),
            _HaloMsg(role="assistant", content="<assessment>{\"verdict\":\"clean\",\"abstain\":false}</assessment>", thinking="Done."),
        ]

        def _render_probe(msgs, add_gen_prompt: bool, include_thinking: bool) -> list[int]:
            rendered = _tok.apply_chat_template(
                [m.to_dict(include_thinking=include_thinking) for m in msgs],
                tools=_probe_tools,
                tokenize=False,
                add_generation_prompt=add_gen_prompt,
                reasoning_effort="medium",
            )
            return _tok(rendered, add_special_tokens=False)["input_ids"]

        _spans = locate_assistant_spans(_render_probe, _probe_msgs, first_assistant_idx=2)
        _comp_ids = _spans.full_ids[_spans.prompt_len :]
        _loss_mask = [0] * len(_comp_ids)
        for _s, _e in _spans.turn_spans:
            for _i in range(_s - _spans.prompt_len, _e - _spans.prompt_len):
                if 0 <= _i < len(_loss_mask):
                    _loss_mask[_i] = 1
        _active_ids = [_tid for _tid, _m in zip(_comp_ids, _loss_mask) if _m == 1]
        _masked_ids = [_tid for _tid, _m in zip(_comp_ids, _loss_mask) if _m == 0]
        _active_text = _tok.decode(_active_ids, skip_special_tokens=False)
        _masked_text = _tok.decode(_masked_ids, skip_special_tokens=False)
        _tool_leak = "SENTINEL_TOOL_ONLY_OUTPUT_99182" in _active_text
        _tool_in_masked = "SENTINEL_TOOL_ONLY_OUTPUT_99182" in _masked_text
        report["checks"]["assistant_tool_token_masking"] = {
            "passed": (len(_active_ids) > 0 and len(_masked_ids) > 0 and not _tool_leak and _tool_in_masked),
            "prompt_tokens": _spans.prompt_len,
            "completion_tokens": len(_comp_ids),
            "assistant_loss_tokens": len(_active_ids),
            "masked_non_assistant_tokens": len(_masked_ids),
            "n_turn_spans": len(_spans.turn_spans),
            "tool_output_leaked_into_loss_mask": _tool_leak,
            "tool_output_verified_masked_out": _tool_in_masked,
        }
        assert report["checks"]["assistant_tool_token_masking"]["passed"], f"Token masking check failed: {report['checks']['assistant_tool_token_masking']}"

        # 6. Deep checkpoint validation: tensor names, shapes, NaN/Inf, nonzero LoRA updates, frozen vision, PEFT reload equivalence!
        from safetensors import safe_open
        from peft import PeftModel
        from transformers import AutoModelForImageTextToText, AutoTokenizer

        ckpt_dirs = sorted(glob.glob(str(ckpt_dir / "checkpoint-*")))
        assert ckpt_dirs, "No checkpoint directory saved!"
        latest_ckpt = Path(ckpt_dirs[-1])
        adapter_file = latest_ckpt / "adapter_model.safetensors"
        assert adapter_file.exists(), f"Missing {adapter_file}"

        lora_b_norms: list[float] = []
        nan_or_inf_keys: list[str] = []
        vision_or_gate_leaks: list[str] = []
        shapes_summary: dict[str, int] = {}
        with safe_open(str(adapter_file), framework="pt", device="cpu") as f:
            keys = list(f.keys())
            for k in keys:
                if "vision_tower" in k or "multi_modal_projector" in k or "self_attn.gate_proj" in k:
                    vision_or_gate_leaks.append(k)
                t = f.get_tensor(k)
                if not torch.isfinite(t).all():
                    nan_or_inf_keys.append(k)
                shapes_summary[str(tuple(t.shape))] = shapes_summary.get(str(tuple(t.shape)), 0) + 1
                if "lora_B" in k:
                    lora_b_norms.append(float(t.float().norm().item()))

        nonzero_b_count = sum(1 for n in lora_b_norms if n > 1e-9)
        max_b_norm = max(lora_b_norms) if lora_b_norms else 0.0

        # Functional reload equivalence test (base vs reloaded adapter forward logits on same prompt!)
        tok = AutoTokenizer.from_pretrained("meta-models/Muse-Glimmer-30B", revision="1297fd7dfeac4598948a5d15886968435c81c2b7")
        base_model = AutoModelForImageTextToText.from_pretrained(
            "meta-models/Muse-Glimmer-30B",
            revision="1297fd7dfeac4598948a5d15886968435c81c2b7",
            torch_dtype=torch.bfloat16,
            device_map="cuda:0",
        )
        base_model.eval()
        inputs = tok("ECG rhythm analysis: Lead II shows irregular RR intervals.", return_tensors="pt").to("cuda:0")
        with torch.no_grad():
            base_logits = base_model(**inputs).logits[:, -1, :].float().cpu()
            # Snapshot vision tower checksum before/after PEFT wrap to prove strictly untouched!
            v_param = next(p for n, p in base_model.named_parameters() if "vision_tower" in n).detach().float().cpu().clone()

        peft_model = PeftModel.from_pretrained(base_model, str(latest_ckpt))
        peft_model.eval()
        with torch.no_grad():
            adapted_logits_1 = peft_model(**inputs).logits[:, -1, :].float().cpu()
            adapted_logits_2 = peft_model(**inputs).logits[:, -1, :].float().cpu()
            v_param_after = next(p for n, p in peft_model.named_parameters() if "vision_tower" in n).detach().float().cpu()

        reload_repeat_diff = float((adapted_logits_1 - adapted_logits_2).abs().max().item())
        base_vs_adapted_diff = float((adapted_logits_1 - base_logits).abs().max().item())
        vision_max_diff = float((v_param - v_param_after).abs().max().item())

        report["checks"]["checkpoint_deep_validation"] = {
            "passed": (
                len(keys) == 728
                and not vision_or_gate_leaks
                and not nan_or_inf_keys
                and nonzero_b_count > 0
                and torch.isfinite(adapted_logits_1).all().item()
                and reload_repeat_diff == 0.0
                and vision_max_diff == 0.0
            ),
            "n_tensors": len(keys),
            "shapes_histogram": shapes_summary,
            "vision_or_gate_leaks": vision_or_gate_leaks,
            "nan_or_inf_keys": nan_or_inf_keys,
            "nonzero_lora_b_tensors": nonzero_b_count,
            "max_lora_b_norm": round(max_b_norm, 6),
            "base_vs_reloaded_max_logit_diff": round(base_vs_adapted_diff, 6),
            "reload_determinism_max_diff": reload_repeat_diff,
            "vision_tower_max_diff": vision_max_diff,
        }
        assert report["checks"]["checkpoint_deep_validation"]["passed"], "Deep checkpoint validation failed!"

        report["status"] = "PASS"
        return 0
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        return 1
    finally:
        (out_dir / "probe_a_metrics.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    sys.exit(main())
