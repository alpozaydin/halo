#!/usr/bin/env bash
# Cross-platform determinism check for the fresh-item generator (NOT RUN: the Docker daemon was not running on
# 8 Dec 2026, and starting it is a system-wide action this agent may not take).
#
# Renders the same items on this Mac and in a linux/amd64 python:3.11-slim container (Modal's build image is
# debian_slim + CPython 3.11 on x86_64), both with the same full lock, then compares the hashes.
#
#   bash docker-determinism.sh <checkout-with-patch-0001-and-0002> <scratch-dir>
#
# <checkout> = a copy of halo-private with research/deep/r2-generator/patches/0001 and 0002 applied.
# Cost: python:3.11-slim (~50 MB pulled) + the lock (~450 MB inside the container), ~2-5 min under emulation.
# Delete afterwards with: docker image rm python:3.11-slim
set -euo pipefail
CHECKOUT=$(cd "$1" && pwd); WORK=$(mkdir -p "$2" && cd "$2" && pwd)
SEED=4242; N=8
docker info >/dev/null 2>&1 || { echo "Docker daemon not running" >&2; exit 1; }

# 1. linux/amd64, CPython 3.11, exact lock, cache inside the container (fetches PTB-XL + kit from the public sources)
docker run --rm --platform linux/amd64 -v "$CHECKOUT":/repo:ro -v "$WORK":/work python:3.11-slim bash -c "
  set -e
  python -m venv /venv && /venv/bin/pip install --quiet --no-deps -r /repo/inek3/ecg/requirements-fresh-py311.txt
  INEK3_FRESH_PYTHON=/venv/bin/python INEK3_FRESH_CACHE=/tmp/cache bash /repo/inek3/ecg/fresh.sh $SEED $N /work/linux
"

# 2. this machine: needs a CPython 3.11 venv with the same lock (set MAC_PY), else uses whatever INEK3_FRESH_PYTHON is
INEK3_FRESH_CACHE="$WORK/mac-cache" bash "$CHECKOUT/inek3/ecg/fresh.sh" $SEED $N "$WORK/mac"

# 3. compare: the record draw, the portable item hash and every image
python3 - "$WORK" <<'EOF'
import json, sys
w = sys.argv[1]
a, b = (json.load(open(f"{w}/{p}/manifest.json")) for p in ("mac", "linux"))
for k in ("draw_sha256", "items_portable_sha256", "images_sha256_list_sha256"):
    print(f"{k:28s} {'SAME' if a[k] == b[k] else 'DIFFERENT'}")
print("mac packages  ", a["environment"]["packages"])
print("linux packages", b["environment"]["packages"])
ha = dict(l.split()[::-1] for l in open(f"{w}/mac/images.sha256"))
hb = dict(l.split()[::-1] for l in open(f"{w}/linux/images.sha256"))
diff = sorted(k for k in ha if ha[k] != hb.get(k))
print(f"{len(diff)} of {len(ha)} images differ", diff[:6])
if diff:
    import numpy as np
    from PIL import Image
    for k in diff[:6]:
        x = np.asarray(Image.open(f"{w}/mac/{k}"), dtype=float); y = np.asarray(Image.open(f"{w}/linux/{k}"), dtype=float)
        d = np.abs(x - y)
        print(f"  {k}: mean |diff| {d.mean():.3f}, >10 grey levels {(d > 10).mean():.4%}, max {d.max():.0f}")
EOF
# If images differ: rerun stage 1 with --variants clean only (isolates imgaug/OpenCV from matplotlib/Agg),
# then compare the kit's raw PNG before the JPEG step (render.py:74-79) to tell rasterisation from encoding.
