#!/usr/bin/env bash
# Fresh ECG eval items for the jury, in one command from a clean checkout:
#
#   bash inek3/ecg/fresh.sh <seed> <n> <outdir> [more inek3.ecg.fresh flags]
#
# Writes <outdir>/items.jsonl (the rows build_dataset writes, scored unchanged by inek3.ecg.predict and
# inek3.ecg.evaluate), <outdir>/images/, <outdir>/images.sha256 and <outdir>/manifest.json.
# The renderer gets its own virtualenv (the kit needs numpy 1.26 and imgaug 0.4.0; never install these into the
# Halo image's own Python). Set INEK3_FRESH_PYTHON to an interpreter that already has the lock installed to skip it.
# Downloads: PyPI wheels, PTB-XL 1.0.3 from PhysioNet, ecg-image-kit files from GitHub at a pinned commit; all
# public, no token. Nothing is written inside the repo.
set -euo pipefail
if [ $# -lt 3 ]; then
  echo "usage: bash inek3/ecg/fresh.sh <seed> <n> <outdir> [inek3.ecg.fresh flags]" >&2
  exit 2
fi
SEED=$1; N=$2; OUT=$3; shift 3
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
CACHE=${INEK3_FRESH_CACHE:-$OUT/.cache}

if [ -n "${INEK3_FRESH_PYTHON:-}" ]; then
  PY=$INEK3_FRESH_PYTHON
else
  VENV=$CACHE/venv
  if [ ! -x "$VENV/bin/python" ]; then
    if command -v uv >/dev/null 2>&1; then
      uv venv --quiet --python 3.11 "$VENV"            # uv fetches a CPython 3.11 build if none is installed
    elif command -v python3.11 >/dev/null 2>&1; then
      python3.11 -m venv "$VENV"
    else
      python3 -m venv "$VENV"
    fi
  fi
  PY=$VENV/bin/python
  MINOR=$("$PY" -c 'import sys; print(f"{sys.version_info[0]}{sys.version_info[1]}")')
  LOCK=$HERE/requirements-fresh-py$MINOR.txt
  if [ ! -f "$LOCK" ]; then
    echo "no lock for Python $MINOR (have py311, py312); set INEK3_FRESH_PYTHON" >&2
    exit 2
  fi
  if ! "$PY" -c 'import imgaug, cv2, wfdb, matplotlib' >/dev/null 2>&1; then
    if [ -x "$VENV/bin/pip" ]; then
      "$VENV/bin/pip" install --quiet --no-deps -r "$LOCK"
    else
      uv pip install --quiet --python "$PY" --no-deps -r "$LOCK"
    fi
  fi
fi

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
cd "$REPO"
# The jury's fresh items come from the fresh half of the frozen fold-10 split (never a patient of the final eval), at
# the training image size, with the heart-rate line and both rhythm label sets. The question must be the one the
# adapter trained on: FRESH_FORMAT_FLAGS follows the full run's build (format (b), build_dataset --measurement-lines);
# change it here if the shipped adapter was built without measurement lines. Later flags override these.
FRESH_FORMAT_FLAGS="--measurement-lines"
PYTHONPATH="$REPO" exec "$PY" -m inek3.ecg.fresh --seed "$SEED" --n "$N" --out "$OUT" --cache "$CACHE" \
  --pool fresh --size full --heart-rate-column HR_Ventr_Global $FRESH_FORMAT_FLAGS "$@"
