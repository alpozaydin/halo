#!/usr/bin/env bash
# ==============================================================================
# Probe B — Base Muse-Glimmer-30B Policy Readiness Probe (PREPARED, NOT LAUNCHED!)
# ==============================================================================
# Hardware target : 1x H200 ($5/hr on HF Jobs)
# Planned spend   : <= $3.00 HF credits ($5/hr x 0.55h = ~$2.75; hard cap 35m = $2.92)
# Automatic stop  : `timeout 2100` (35 min hard cap inside container) + HF Jobs `--timeout 35m`
# Governance      : Uses $HF_TOKEN via secret env ONLY (ZERO hardcoded tokens!), $0 team Modal pool, $0 WC!
# ==============================================================================
set -euo pipefail

: "${HF_TOKEN:?ERROR: Export HF_TOKEN via secret manager before running Probe B}"
REPO_ROOT="${REPO_ROOT:-$(pwd)}"
PROBE_OUT="${PROBE_OUT:-/tmp/cardiolab_probe_b}"
SANDBOX_BACKEND="${SANDBOX_BACKEND:-bubblewrap}"
VLLM_PORT="${VLLM_PORT:-8000}"
HARD_TIMEOUT_SEC="${HARD_TIMEOUT_SEC:-2100}"  # 35 min hard cap -> <= $2.92 on 1x H200

mkdir -p "${PROBE_OUT}"
VLLM_PID=""
cleanup() {
  if [[ -n "${VLLM_PID}" ]] && kill -0 "${VLLM_PID}" 2>/dev/null; then
    kill "${VLLM_PID}" || true
    wait "${VLLM_PID}" || true
  fi
}
trap cleanup EXIT

echo "[Probe B] Launching vLLM on GPU 0 (Muse-Glimmer-30B pinned revision)"
CUDA_VISIBLE_DEVICES=0 vllm serve meta-models/Muse-Glimmer-30B \
  --revision 1297fd7dfeac4598948a5d15886968435c81c2b7 \
  --host 127.0.0.1 \
  --port "${VLLM_PORT}" \
  --dtype bfloat16 \
  --max-model-len 16384 \
  --gpu-memory-utilization 0.90 \
  --enable-auto-tool-choice \
  --tool-call-parser muse_glimmer \
  --reasoning-parser muse_glimmer \
  --chat-template "${REPO_ROOT}/jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja" \
  > "${PROBE_OUT}/vllm_server.log" 2>&1 &
VLLM_PID=$!

for i in $(seq 1 72); do
  if curl -sf "http://127.0.0.1:${VLLM_PORT}/health" >/dev/null; then
    echo "[Probe B] vLLM healthy after $((i*5))s"
    break
  fi
  if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
    tail -n 60 "${PROBE_OUT}/vllm_server.log"
    exit 1
  fi
  sleep 5
done

echo "[Probe B] Running stratified 36-task x k=8 readiness evaluation (288 episodes)"
timeout "${HARD_TIMEOUT_SEC}" env PYTHONPATH="${REPO_ROOT}" python3 \
  "${REPO_ROOT}/inek3/cardiolab/launchers/probe_b_readiness.py" \
  --dataset "${REPO_ROOT}/inek3/cardiolab/data/pilot1_v1/dev.jsonl" \
  --base-url "http://127.0.0.1:${VLLM_PORT}/v1" \
  --per-family 4 \
  --k 8 \
  --concurrency 16 \
  --sandbox-backend "${SANDBOX_BACKEND}" \
  --output-json "${PROBE_OUT}/probe_b_with_tools.json"

echo "[Probe B] Running Base-no-tools 36-task x k=1 control (if time remains)"
timeout 300 env PYTHONPATH="${REPO_ROOT}" python3 \
  "${REPO_ROOT}/inek3/cardiolab/launchers/probe_b_readiness.py" \
  --dataset "${REPO_ROOT}/inek3/cardiolab/data/pilot1_v1/dev.jsonl" \
  --base-url "http://127.0.0.1:${VLLM_PORT}/v1" \
  --per-family 4 \
  --k 1 \
  --concurrency 16 \
  --no-tools \
  --sandbox-backend "${SANDBOX_BACKEND}" \
  --output-json "${PROBE_OUT}/probe_b_no_tools.json"
