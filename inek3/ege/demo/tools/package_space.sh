#!/bin/sh
# Copy exactly what the static Space serves into <out>: page, display/thumb images, the answers JSON, README.
# No model inputs, no backend code, no tests. Refuses to package the INVENTED mock answers unless --allow-mock is
# given (for a private preview only): a public page must show real stored outputs (runbook step 7 first).
set -eu
HERE=$(cd "$(dirname "$0")/.." && pwd)
OUT=${1:?usage: package_space.sh <output folder> [--allow-mock]}
ALLOW_MOCK=${2:-}
if [ ! -f "$HERE/contract/stored_outputs.json" ] && [ "$ALLOW_MOCK" != "--allow-mock" ]; then
  echo "error: contract/stored_outputs.json is missing. Run 'modal run modal_app.py::store_gallery' first," >&2
  echo "       or pass --allow-mock for a private preview (the page then shows invented, stamped answers)." >&2
  exit 1
fi
mkdir -p "$OUT/contract" "$OUT/gallery"
cp "$HERE/index.html" "$HERE/demos.html" "$HERE/app.js" "$HERE/upload.js" "$HERE/style.css" "$OUT/"
cp "$HERE/space/README.md" "$OUT/README.md"
cp -R "$HERE/gallery/display" "$HERE/gallery/thumb" "$OUT/gallery/"
# The write-up (writeup.html, from tools/build_blog_page.py), the full report (report.html, from tools/build_writeup_page.py) and their figures.
if [ ! -f "$HERE/writeup.html" ] || [ ! -f "$HERE/report.html" ] || [ ! -d "$HERE/writeup" ]; then
  echo "error: writeup.html, report.html or writeup/ is missing. Run tools/build_blog_page.py and tools/build_writeup_page.py first." >&2
  exit 1
fi
cp "$HERE/writeup.html" "$OUT/"
cp "$HERE/report.html" "$OUT/"
cp -R "$HERE/writeup" "$OUT/"
if [ -f "$HERE/contract/stored_outputs.json" ]; then
  cp "$HERE/contract/stored_outputs.json" "$OUT/contract/"
else
  cp "$HERE/contract/mock_outputs.json" "$OUT/contract/"
fi
du -sh "$OUT"
