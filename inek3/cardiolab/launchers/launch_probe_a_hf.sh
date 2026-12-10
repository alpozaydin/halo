#!/usr/bin/env bash
# ==============================================================================
# Probe A HF Jobs Launcher — Real Two-Job `--network-group` Topology (<= $4.50)
# ==============================================================================
# Job 1 (`vllm`)    : h200 ($5/hr, --timeout 22m -> max $1.83) on halo:vllm-0.32.0-1.3.0
# Job 2 (`trainer`) : h200 ($5/hr, --timeout 22m -> max $1.83) on halo:hopper-1.3.0
# Combined worst-case spend: $3.67 (strictly <= $4.50 cap!).
# W&B disabled (`report_to=none`), $0 Modal, $0 White Circle.
#
# PRE-REQUISITE: Run `launch_probe_0_hf.sh` ($0.001) first and confirm Bubblewrap PASS!
# ==============================================================================
set -euo pipefail

SRC_ARCHIVE_NAME="${SRC_ARCHIVE_NAME:?Export SRC_ARCHIVE_NAME (e.g. cardiolab_v4_<sha>.tar.gz)}"
SRC_SHA256="${SRC_SHA256:?Export SRC_SHA256 matching staged bucket archive}"
BUCKET="${HF_BUCKET:-alpozaydin/cardiolab-runs}"
NET_GROUP="${NET_GROUP:-cardiolab-probe-a}"

VLLM_IMAGE="public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0@sha256:d52223b873a9e58f281591b1fb1f149d8fd5a75da2ed44ddb6cf18c729f930db"
HOPPER_IMAGE="public.ecr.aws/whitecircle/halo:hopper-1.3.0@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5"

echo "[Probe A] Launching Job 1/2: vLLM server (h200, timeout 22m, max \$1.83)"
VLLM_JOB_OUT=$(uvx --from "huggingface_hub>=1.8.0" hf jobs run --detach \
  --name cardiolab-probe-a-vllm \
  --flavor h200 \
  --timeout 22m \
  --network-group "${NET_GROUP}" \
  --network-alias vllm \
  --secrets HF_TOKEN \
  -e VLLM_SERVER_DEV_MODE=1 \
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
      --gpu-memory-utilization 0.88 \
      --enable-prefix-caching \
      --enable-auto-tool-choice \
      --tool-call-parser muse_glimmer \
      --reasoning-parser muse_glimmer \
      --return-tokens-as-token-ids \
      --logprobs-mode processed_logprobs \
      --chat-template /tmp/cardiolab_src/jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja \
      --weight-transfer-config '{\"backend\":\"nccl\"}'
  ")
echo "${VLLM_JOB_OUT}"

echo "[Probe A] Launching Job 2/2: Hopper Trainer & Deep Verifier (h200, timeout 22m, max \$1.83)"
uvx --from "huggingface_hub>=1.8.0" hf jobs run --detach \
  --name cardiolab-probe-a-trainer \
  --flavor h200 \
  --timeout 22m \
  --network-group "${NET_GROUP}" \
  --secrets HF_TOKEN \
  -e HF_HOME=/outputs/hf \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e "SRC_ARCHIVE_NAME=${SRC_ARCHIVE_NAME}" \
  -e "SRC_SHA256=${SRC_SHA256}" \
  -v "hf://buckets/${BUCKET}:/outputs" \
  "${HOPPER_IMAGE}" -- \
  bash -lc '
    set -euo pipefail
    echo "${SRC_SHA256}  /outputs/src/${SRC_ARCHIVE_NAME}" | sha256sum -c -
    mkdir -p /tmp/cardiolab_src
    tar -xzf "/outputs/src/${SRC_ARCHIVE_NAME}" -C /tmp/cardiolab_src
    export CARDIOLAB_SRC=/tmp/cardiolab_src
    export PYTHONPATH="/tmp/cardiolab_src:/workspace"
    python3 /tmp/cardiolab_src/inek3/cardiolab/launchers/probe_a_verify.py
  '

echo "[Probe A] Both jobs submitted. Remember to cancel cardiolab-probe-a-vllm as soon as cardiolab-probe-a-trainer finishes!"
