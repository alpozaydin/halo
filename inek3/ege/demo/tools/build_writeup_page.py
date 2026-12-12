"""Build the full technical report as a page of the demo Space: report.html plus its five figures in writeup/.

The short write-up that judges open first is writeup.html, built by tools/build_blog_page.py from blog.md.

The source is the team repo's writeup/draft.md and its figures (inek3-halo, folder writeup/). Run from the demo folder:

    uv run --no-project --with markdown python tools/build_writeup_page.py <inek3-halo>/writeup [--allow-tbd]

Placeholders of the form [[TBD ...]] stop the build unless --allow-tbd is given. With it they show highlighted,
so a draft page never passes for the final one.
"""
import argparse
import html
import re
import shutil
from pathlib import Path

import markdown

ap = argparse.ArgumentParser()
ap.add_argument("src", type=Path, help="folder that holds draft.md and fig*.png")
ap.add_argument("--allow-tbd", action="store_true")
args = ap.parse_args()

here = Path(__file__).resolve().parent.parent
text = (args.src / "draft.md").read_text()
tbd = re.findall(r"\[\[TBD[^\]]*\]\]", text)
if tbd and not args.allow_tbd:
    raise SystemExit(f"{len(tbd)} placeholders left, for example {tbd[0]}. Fill them or pass --allow-tbd.")
text = re.sub(r"\[\[(TBD[^\]]*)\]\]", lambda m: f'<mark class="tbd">{html.escape(m.group(1))}</mark>', text)

figs = sorted(set(re.findall(r"\]\((fig\d-[a-z0-9-]+\.(?:png|jpg))\)", text)))
out_dir = here / "writeup"
out_dir.mkdir(exist_ok=True)
for f in figs:
    shutil.copyfile(args.src / f, out_dir / f)
    text = text.replace(f"]({f})", f"](writeup/{f})")

# Light theme only. Each rule is (selector, declarations), joined into CSS below.
RULES = [
    (":root", ["color-scheme: light"]),
    ("body", ["margin: 0", "background: #fdfcfb", "color: #1d2130",
              "font: 17px/1.6 -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif"]),
    (".banner", ["background: #fbeff0", "border-bottom: 1px solid #f0d6da", "padding: 0.5rem 16px", "font-size: 14px"]),
    ("main", ["max-width: 46rem", "margin: 0 auto", "padding: 1.5rem 16px 4rem"]),
    ("nav", ["font-size: 15px", "margin-bottom: 1rem"]),
    ("h1", ["font-size: 2rem", "line-height: 1.2", "margin: 0.5rem 0 0.75rem"]),
    ("h2", ["font-size: 1.35rem", "margin: 2.4rem 0 0.6rem", "padding-top: 0.6rem", "border-top: 1px solid #dfe1e6"]),
    ("a", ["color: #1f4fa8"]),
    ("img", ["max-width: 100%", "height: auto", "border: 1px solid #dfe1e6", "background: #fff"]),
    ("em", ["color: #5b6070"]),
    ("table", ["border-collapse: collapse", "width: 100%", "font-size: 15px", "margin: 1rem 0", "display: block",
               "overflow-x: auto"]),
    ("th, td", ["border-bottom: 1px solid #dfe1e6", "padding: 0.35rem 0.5rem", "text-align: left", "vertical-align: top"]),
    ("th", ["background: #f3f4f7"]),
    ("code", ["font-size: 0.88em", "background: #f1f2f5", "padding: 0.05rem 0.25rem", "border-radius: 3px"]),
    ("pre", ["background: #f1f2f5", "padding: 0.8rem 1rem", "overflow-x: auto", "border-radius: 4px",
             "font-size: 13.5px", "line-height: 1.45"]),
    ("pre code", ["background: none", "padding: 0"]),
    ("mark.tbd", ["background: #fff3bf"]),
]
SEP = chr(59) + " "
css = "\n".join(f"    {sel} {{ {SEP.join(decls)} }}" for sel, decls in RULES)

body = markdown.markdown(text, extensions=["tables", "fenced_code", "sane_lists"])
title = re.search(r"^# (.+)$", text, re.M).group(1)
page = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{html.escape(title)}</title>
  <meta name="description" content="Write-up of team inek[3]: Muse Glimmer 30B fine-tuned with Halo to read 12-lead ECG images. Not a medical device.">
  <style>
{css}
  </style>
</head>
<body>
  <div class="banner"><strong>Research work. Not a medical device.</strong> Never use it to make a decision about anyone's care.</div>
  <main>
    <nav><a href="writeup.html">Short write-up</a> · <a href="index.html">Demo</a></nav>
{body}
  </main>
</body>
</html>
"""
(here / "report.html").write_text(page)
print(f"report.html: {len(text.split())} words, {len(figs)} figures, {len(tbd)} placeholders")
