#!/bin/sh
# Apply the round-4 patch chain G -> L -> S -> A core -> A phone to a clean copy of inek3/ at work dbe1ceff,
# then run the combined unittest suite and G's CPU test (recipe/tests/t1_patch_cpu.py) on the result.
# CPU only, no network. Needs python3 with jinja2 and numpy/Pillow (as the team tests do).
# Usage, from anywhere inside a halo-private checkout that has commit dbe1ceff (origin/work):
#   sh inek3/ege/research/round4/verify_chain.sh <empty scratch dir>
set -e
[ -n "$1" ] || { echo "usage: sh verify_chain.sh <empty scratch dir>"; exit 2; }
R=$(cd "$(dirname "$0")" && pwd)
BASE=dbe1ceff
T=$1/chain; C=$1/chainroot
rm -rf "$T" "$C"; mkdir -p "$T" "$C/a" "$C/b" "$T/gtest"
git -C "$(git -C "$R" rev-parse --show-toplevel)" archive "$BASE" inek3 jinja-templates/muse-glimmer | tar -x -C "$T"
cd "$T"
for p in "$R/recipe/patch/r4-recipe-route-probe.patch" "$R/rare/r4-rare-patch.diff" "$R/scale/measurement-lines-on-rare.patch" \
         "$R/abstain/abstain-core-on-gls.patch" "$R/abstain/phone-render-on-gls-core.patch"; do
  patch -p1 -s < "$p"; echo "applied $(basename "$p") ($(shasum "$p" | cut -c1-8))"
done
find . -name '*.orig' -delete
echo "rejects: $(find . -name '*.rej' | wc -l | tr -d ' ')"
PYTHONDONTWRITEBYTECODE=1 python3 -W error::ResourceWarning -m unittest discover -s inek3/ecg/tests -t . 2>&1 | tail -3
# G's test wants patch/a (base layout) and patch/b (patched inek3/ next to Halo's jinja-templates/).
cp -R "$T/jinja-templates" "$C/a/"; cp -R "$T/jinja-templates" "$C/b/"; cp -R "$T/inek3" "$C/b/"
sed -e "s#^PATCH = HERE.parent / \"patch\"#PATCH = __import__('pathlib').Path('$C')#" "$R/recipe/tests/t1_patch_cpu.py" > "$T/gtest/t1_patch_cpu.py"
cd "$T/gtest" && PYTHONDONTWRITEBYTECODE=1 python3 t1_patch_cpu.py > g.out 2>&1 || true
echo "G t1_patch_cpu: $(grep -c '^PASS' g.out) PASS, $(grep -c '^FAIL' g.out) FAIL"
