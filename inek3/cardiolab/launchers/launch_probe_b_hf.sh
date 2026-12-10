#!/usr/bin/env bash
# ==============================================================================
# Probe B HF Jobs Launcher — Stratified Base Policy Readiness (<= $3.00)
# ==============================================================================
# ONLY run AFTER Probe A passes all critical infrastructure and security checks!
# Job 1 (`vllm`)   : h200 ($5/hr, --timeout 32m -> max $2.67) on halo:vllm-0.32.0-1.3.0
# Job 2 (`client`) : cpu-upgrade ($0.03/hr, --timeout 32m -> max $0.016) on halo:hopper-1.3.0
# Combined worst-case spend: $2.69 (strictly <= $3.00 cap!).
# Evaluates on fixed stratified `dev.jsonl` (36 tasks x k=8 = 288 episodes; NEVER eval_frozen!).
# ==============================================================================
set -euo pipefail

SRC_ARCHIVE_NAME="${SRC_ARCHIVE_NAME:?Export SRC_ARCHIVE_NAME (e.g. cardiolab_v4_<sha>.tar.gz)}"
SRC_SHA256="${SRC_SHA256:?Export SRC_SHA256 matching staged bucket archive}"
BUCKET="${HF_BUCKET:-alpozaydin/cardiolab-runs}"
NET_GROUP="${NET_GROUP:-cardiolab-probe-b}"

VLLM_IMAGE="public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0@sha256:d52223b873a9e58f281591b1fb1f149d8fd5a75da2ed44ddb6cf18c729f930db"
HOPPER_IMAGE="public.ecr.aws/whitecircle/halo:hopper-1.3.0@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5"

echo "[Probe B] Launching Job 1/2: vLLM server (h200, timeout 32m, max \$2.67)"
uvx --from "huggingface_hub>=1.8.0" hf jobs run --detach \
  --name cardiolab-probe-b-vllm \
  --flavor h200 \
  --timeout 32m \
  --network-group "${NET_GROUP}" \
  --network-alias vllm \
  --secrets HF_TOKEN \
  -e HF_HOME=/outputs/hf \
  -v "hf://buckets/${BUCKET}:/outputs" \
  "${VLLM_IMAGE}" -- \
  bash -lc "
    set -euo pipefail
    echo '${SRC_SHA256}  /outputs/src/${SRC_ARCHIVE_NAME}' | sha256sum -c -
    mkdir -p /tmp/cardiolab_src
    tar -xzf '/outputs/src/${SRC_ARCHIVE_NAME}' -C /tmp/cardiolab_src
    exec vllm serve meta-models/Muse-Glimmer-30B \
      --revision 1297fd7dfeac4598948a5d15886968435c81c2b7 \
      --host 0.0.0.0 --port 8000 \
      --dtype bfloat16 \
      --max-model-len 16384 \
      --gpu-memory-utilization 0.90 \
      --enable-prefix-caching \
      --enable-auto-tool-choice \
      --tool-call-parser muse_glimmer \
      --reasoning-parser muse_glimmer \
      --chat-template /tmp/cardiolab_src/jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja
  "

echo "[Probe B] Launching Job 2/2: Readiness Client (cpu-upgrade, timeout 32m, max \$0.02)"
uvx --from "huggingface_hub>=1.8.0" hf jobs run --detach \
  --name cardiolab-probe-b-client \
  --flavor cpu-upgrade \
  --timeout 32m \
  --network-group "${NET_GROUP}" \
  --secrets HF_TOKEN \
  -e "SRC_ARCHIVE_NAME=${SRC_ARCHIVE_NAME}" \
  -e "SRC_SHA256=${SRC_SHA256}" \
  -v "hf://buckets/${BUCKET}:/outputs" \
  "${HOPPER_IMAGE}" -- \
  bash -lc '
    set -euo pipefail
    echo "${SRC_SHA256}  /outputs/src/${SRC_ARCHIVE_NAME}" | sha256sum -c -
    mkdir -p /tmp/cardiolab_src
    tar -xzf "/outputs/src/${SRC_ARCHIVE_NAME}" -C /tmp/cardiolab_src
    mkdir -p /run/fullproc && mount -t proc proc /run/fullproc || true
    export PYTHONPATH="/tmp/cardiolab_src:/workspace"
    VLLM_URL="http://${HF_NETWORK_GROUP_PREFIX:-}vllm:8000"
    for i in $(seq 1 90); do
      curl -sf "${VLLM_URL}/health" >/dev/null && break
      sleep 5
    done
    python3 /tmp/cardiolab_src/inek3/cardiolab/launchers/probe_b_readiness.py \
      --dataset /tmp/cardiolab_src/inek3/cardiolab/data/pilot1_v1/dev.jsonl \
      --base-url "${VLLM_URL}/v1" \
      --per-family 4 --k 8 --concurrency 16 \
      --sandbox-backend bubblewrap \
      --output-json /outputs/probes/probe_b/probe_b_with_tools.json
  '
