#!/bin/sh
# Copy exactly what the static Space serves into <out>: the write-up, the full report, their figures and the README.
# The recorded-examples page was removed on Dec 14 (team decision), so index.html only sends visitors to the write-up.
set -eu
HERE=$(cd "$(dirname "$0")/.." && pwd)
OUT=${1:?usage: package_space.sh <output folder>}
mkdir -p "$OUT"
cp "$HERE/space/README.md" "$OUT/README.md"
cp "$HERE/space/social-card.png" "$OUT/social-card.png"
# The write-up (writeup.html, from tools/build_blog_page.py), the full report (report.html, from tools/build_writeup_page.py) and their figures.
if [ ! -f "$HERE/writeup.html" ] || [ ! -f "$HERE/report.html" ] || [ ! -d "$HERE/writeup" ]; then
  echo "error: writeup.html, report.html or writeup/ is missing. Run tools/build_blog_page.py and tools/build_writeup_page.py first." >&2
  exit 1
fi
cp "$HERE/writeup.html" "$OUT/"
cp "$HERE/report.html" "$OUT/"
cp -R "$HERE/writeup" "$OUT/"
cat > "$OUT/index.html" <<'HTML'
<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta http-equiv="refresh" content="0, url=writeup.html">
<title>Glimmer-ECG</title></head>
<body style="background:#fff"><p><a href="writeup.html">Glimmer-ECG write-up</a></p></body></html>
HTML
du -sh "$OUT"
