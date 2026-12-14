#!/bin/sh
# Copy exactly what the static Space serves into <out>: the write-up, its figures and the README.
# The full report (report.html) is no longer published (Dec 14), so it is not copied.
# The recorded-examples page was removed on Dec 14 (team decision), so index.html only sends visitors to the write-up.
set -eu
HERE=$(cd "$(dirname "$0")/.." && pwd)
OUT=${1:?usage: package_space.sh <output folder>}
mkdir -p "$OUT"
cp "$HERE/space/README.md" "$OUT/README.md"
cp "$HERE/space/social-card.png" "$OUT/social-card.png"
# The 55-second demo video (from the team repo, writeup/video/glimmer-ecg-demo.mp4), linked as partner.video in the manifest.
cp "$HERE/space/glimmer-ecg-demo.mp4" "$OUT/glimmer-ecg-demo.mp4"
# The write-up (writeup.html, from tools/build_blog_page.py) and its figures.
if [ ! -f "$HERE/writeup.html" ] || [ ! -d "$HERE/writeup" ]; then
  echo "error: writeup.html or writeup/ is missing. Run tools/build_blog_page.py first." >&2
  exit 1
fi
cp "$HERE/writeup.html" "$OUT/"
cp -R "$HERE/writeup" "$OUT/"
cat > "$OUT/index.html" <<'HTML'
<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta http-equiv="refresh" content="0, url=writeup.html">
<title>Glimmer-ECG</title></head>
<body style="background:#fff"><p><a href="writeup.html">Glimmer-ECG write-up</a></p></body></html>
HTML
du -sh "$OUT"
