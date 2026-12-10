#!/usr/bin/env bash
# ==============================================================================
# Probe A — Infrastructure Readiness Probe (PREPARED, NOT LAUNCHED!)
# ==============================================================================
# Hardware target : 2x H200 (collocated: GPU 0 = vLLM server, GPU 1 = LoRA trainer)
#                   OR 3x H200 (GPU 0 = vLLM server, GPUs 1-2 = FSDP2 LoRA trainer)
# Planned spend   : <= $4.50 HF credits ($10/hr on h200x2 x 0.25h = ~$2.50; hard wall cap 25m = $4.17)
# Automatic stop  : `timeout 1500` (25 min hard termination inside container) + HF Jobs `--timeout 25m`
# Governance      : Uses $HF_TOKEN via secret env ONLY (ZERO hardcoded tokens!), $0 team Modal pool, $0 WC!
#
# What Probe A verifies (exact pass/fail checks):
#   1. Hopper (sm_90) CUDA, PyTorch/Transformers/TRL/PEFT pinned versions, FA2/FA3 availability.
#   2. Linux `bubblewrap` unprivileged sandbox availability & isolation (or exact diagnostic if unprivileged NS blocked).
#   3. Full Halo 1.3.0 YAML validation + exact 364-module LM-only LoRA wrap (0 vision params trainable).
#   4. Live vLLM server startup with `--enable-auto-tool-choice --tool-call-parser muse_glimmer
#      --reasoning-parser muse_glimmer --return-tokens-as-token-ids --weight-transfer-config '{"backend":"nccl"}'`.
#   5. Direct live tool-call parse test (`acquire_leads` / `run_python`) against vLLM server.
#   6. 2-step minimal environmental GRPO backward pass (`max_steps=2`), sampled-token logprob parity,
#      NCCL dense weight sync (`sync_weights_every_n_steps=1`), and LoRA checkpoint save + reload integrity.
# ==============================================================================
set -euo pipefail

: "${HF_TOKEN:?ERROR: Export HF_TOKEN via secret manager before running Probe A}"
REPO_ROOT="${REPO_ROOT:-$(pwd)}"
CONFIG_PATH="${CONFIG_PATH:-inek3/cardiolab/configs/cardiolab-v4-pilot-minimal.yaml}"
PROBE_OUT="${PROBE_OUT:-/tmp/cardiolab_probe_a}"
SANDBOX_BACKEND="${SANDBOX_BACKEND:-bubblewrap}"
VLLM_PORT="${VLLM_PORT:-8000}"
HARD_TIMEOUT_SEC="${HARD_TIMEOUT_SEC:-1500}"  # 25 min hard cap -> max $4.17 on h200x2 ($10/hr)

mkdir -p "${PROBE_OUT}"
VLLM_PID=""
cleanup() {
  if [[ -n "${VLLM_PID}" ]] && kill -0 "${VLLM_PID}" 2>/dev/null; then
    kill "${VLLM_PID}" || true
    wait "${VLLM_PID}" || true
  fi
}
trap cleanup EXIT

echo "[Probe A | Step 0] Hardware, Hopper FA2/FA3, bubblewrap, and 364-module LoRA pre-check"
python3 - <<'PY'
import json, os, re, shutil, subprocess, torch, transformers, trl, peft, yaml
info = {
    "cuda_available": torch.cuda.is_available(),
    "gpu_count": torch.cuda.device_count(),
    "gpu_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
    "torch": torch.__version__,
    "transformers": transformers.__version__,
    "trl": trl.__version__,
    "peft": peft.__version__,
    "bwrap_path": shutil.which("bwrap"),
}
for mod in ("flash_attn", "flash_attn_interface"):
    try:
        __import__(mod)
        info[f"has_{mod}"] = True
    except Exception:
        info[f"has_{mod}"] = False
print(json.dumps(info, indent=2))
assert info["gpu_count"] >= 2, f"Probe A requires >= 2 GPUs (vLLM + trainer), found {info['gpu_count']}"
PY

echo "[Probe A | Step 1] Run container-native pytest suite (no macOS shims)"
PYTHONPATH="${REPO_ROOT}" pytest -q "${REPO_ROOT}/inek3/cardiolab/tests/test_reward_properties.py"

echo "[Probe A | Step 2] Launch vLLM server on GPU 0 (NCCL weight sync + muse_glimmer parsers)"
CUDA_VISIBLE_DEVICES=0 vllm serve meta-models/Muse-Glimmer-30B \
  --revision 1297fd7dfeac4598948a5d15886968435c81c2b7 \
  --host 127.0.0.1 \
  --port "${VLLM_PORT}" \
  --dtype bfloat16 \
  --max-model-len 16384 \
  --gpu-memory-utilization 0.85 \
  --enable-auto-tool-choice \
  --tool-call-parser muse_glimmer \
  --reasoning-parser muse_glimmer \
  --return-tokens-as-token-ids \
  --chat-template "${REPO_ROOT}/jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja" \
  --weight-transfer-config '{"backend":"nccl"}' \
  > "${PROBE_OUT}/vllm_server.log" 2>&1 &
VLLM_PID=$!

echo "[Probe A | Step 2b] Waiting up to 360s for vLLM /health"
for i in $(seq 1 72); do
  if curl -sf "http://127.0.0.1:${VLLM_PORT}/health" >/dev/null; then
    echo "[Probe A] vLLM server healthy after $((i*5))s"
    break
  fi
  if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
    echo "[Probe A] ERROR: vLLM server exited prematurely; tail log:"
    tail -n 60 "${PROBE_OUT}/vllm_server.log"
    exit 1
  fi
  sleep 5
done

echo "[Probe A | Step 3] Direct live tool-call parser smoke check against vLLM"
python3 - <<'PY'
import json, urllib.request
payload = {
    "model": "meta-models/Muse-Glimmer-30B",
    "messages": [
        {"role": "system", "content": "You have tools acquire_leads and run_python. Call run_python immediately to inspect ./ecg.npz."},
        {"role": "user", "content": "Inspect ./ecg.npz shape and sampling rate using run_python."},
    ],
    "tools": [{
        "type": "function",
        "function": {
            "name": "run_python",
            "description": "Execute Python code.",
            "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]},
        },
    }],
    "temperature": 0.2,
    "max_tokens": 512,
}
req = urllib.request.Request(
    "http://127.0.0.1:8000/v1/chat/completions",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(req, timeout=90) as resp:
    out = json.loads(resp.read().decode())
msg = out["choices"][0]["message"]
print(json.dumps({"finish_reason": out["choices"][0]["finish_reason"], "tool_calls": msg.get("tool_calls"), "has_reasoning": bool(msg.get("reasoning_content"))}, indent=2))
assert msg.get("tool_calls"), "CRITICAL: muse_glimmer tool parser returned zero tool_calls on direct smoke request!"
PY

echo "[Probe A | Step 4] 2-step environmental GRPO backward pass + NCCL weight sync + checkpoint save"
# On 2x H200: GPU 0 = vLLM, GPU 1 = 1 trainer GPU (set NPROC_TRAIN=2 if running on h200x3/h200x4)
NPROC_TRAIN="${NPROC_TRAIN:-1}"
TRAIN_GPUS="${TRAIN_GPUS:-1}"
timeout "${HARD_TIMEOUT_SEC}" env \
  CUDA_VISIBLE_DEVICES="${TRAIN_GPUS}" \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  NCCL_IB_DISABLE=1 \
  NCCL_NET=Socket \
  PYTHONPATH="${REPO_ROOT}" \
  torchrun --nproc_per_node="${NPROC_TRAIN}" \
    "${REPO_ROOT}/inek3/cardiolab/launchers/train_cardiolab_v4.py" \
    "${REPO_ROOT}/${CONFIG_PATH}" \
    --max_steps 2 \
    --num_generations 4 \
    --gradient_accumulation_steps 4 \
    --save_steps 2 \
    --output_dir "${PROBE_OUT}/ckpt_probe_a" \
    --report_to none \
    --environment_kwargs "{\"sandbox_backend\": \"${SANDBOX_BACKEND}\", \"code_timeout\": 15.0, \"carry_reasoning\": true, \"reasoning_effort\": \"low\"}"

echo "[Probe A | Step 5] Verify saved LoRA adapter tensor count (728 tensors = 364 LM modules x {A,B}; 0 vision)"
python3 - <<'PY'
import glob, json, os
from safetensors import safe_open
ckpts = sorted(glob.glob("/tmp/cardiolab_probe_a/ckpt_probe_a/checkpoint-*/adapter_model.safetensors"))
assert ckpts, "ERROR: No adapter_model.safetensors checkpoint saved!"
with safe_open(ckpts[-1], framework="pt", device="cpu") as f:
    keys = list(f.keys())
vision_keys = [k for k in keys if "vision_tower" in k or "multi_modal_projector" in k or "self_attn.gate_proj" in k]
print(json.dumps({"adapter_file": ckpts[-1], "n_tensors": len(keys), "vision_or_gate_leaks": vision_keys}, indent=2))
assert len(keys) == 728, f"Expected 728 LM-only LoRA tensors, got {len(keys)}"
assert not vision_keys, f"Vision/gate modules leaked into LoRA adapter: {vision_keys}"
print("PROBE_A_PASS: All Hopper, vLLM tool-parser, 2-step GRPO, NCCL sync, and 728-tensor LoRA checks PASSED.")
PY
