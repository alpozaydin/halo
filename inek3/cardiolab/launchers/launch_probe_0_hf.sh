#!/usr/bin/env bash
# ==============================================================================
# Probe 0 Launcher — $0.001 CPU-Basic Bubblewrap Fail-Closed Check on HF Jobs
# ==============================================================================
# Runs BEFORE Probe A ($4.50) to prove BubblewrapSandbox + security isolation works
# inside HF Jobs unprivileged containers without wasting GPU credits.
# Requires rotated HF_TOKEN exported in environment (or `hf auth login` as alpozaydin).
# ==============================================================================
set -euo pipefail

SRC_ARCHIVE_NAME="${SRC_ARCHIVE_NAME:?Export SRC_ARCHIVE_NAME (e.g. cardiolab_v4_<sha>.tar.gz)}"
SRC_SHA256="${SRC_SHA256:?Export SRC_SHA256 matching staged bucket archive}"
BUCKET="${HF_BUCKET:-alpozaydin/cardiolab-runs}"
HOPPER_IMAGE="public.ecr.aws/whitecircle/halo:hopper-1.3.0@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5"

uvx --from "huggingface_hub>=1.8.0" hf jobs run \
  --name cardiolab-probe-0-bwrap \
  --flavor cpu-basic \
  --timeout 4m \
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
    export PYTHONPATH="/tmp/cardiolab_src:/workspace"
    python3 /tmp/cardiolab_src/inek3/cardiolab/launchers/probe_0_sandbox_check.py
  '
