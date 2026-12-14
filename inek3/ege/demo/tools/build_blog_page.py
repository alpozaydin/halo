"""Build the short write-up as the page judges open first: writeup.html on the demo Space, figures in writeup/.

The source is the team repo's writeup/blog.md and its figures (inek3-halo, folder writeup/). Run from the demo folder:

    uv run --no-project --with markdown python tools/build_blog_page.py <inek3-halo>/writeup

With --report it builds the full technical report, report.html, from draft.md in the same layout.
Placeholders of the form [[TBD ...]] stop the build.
"""
import argparse
import html
import re
import shutil
from pathlib import Path

import markdown

ap = argparse.ArgumentParser()
ap.add_argument("src", type=Path, help="folder that holds blog.md, draft.md and fig*.png")
ap.add_argument("--report", action="store_true", help="build report.html from draft.md instead of writeup.html from blog.md")
args = ap.parse_args()
SOURCE, OUT = ("draft.md", "report.html") if args.report else ("blog.md", "writeup.html")

here = Path(__file__).resolve().parent.parent
text = (args.src / SOURCE).read_text()
# The report links figures by bare file name. The page serves them from writeup/.
text = re.sub(r"\]\((fig\d-[a-z0-9-]+\.(?:png|jpg))\)", r"](writeup/\1)", text)
tbd = re.findall(r"\[\[TBD[^\]]*\]\]", text)
if tbd:
    raise SystemExit(f"{len(tbd)} placeholders left, for example {tbd[0]}.")

figs = sorted(set(re.findall(r"writeup/(fig\d-[a-z0-9-]+\.(?:png|jpg))", text)))
out_dir = here / "writeup"
out_dir.mkdir(exist_ok=True)
for f in figs:
    shutil.copyfile(args.src / f, out_dir / f)

# Light theme only. Each rule is (selector, declarations), joined into CSS below.
INK, MUTED, LINE, ACCENT, PAPER = "#1d2130", "#5b6070", "#dfe1e6", "#b3261e", "#fdfcfb"
RULES = [
    (":root", ["color-scheme: light"]),
    ("body", ["margin: 0", f"background: {PAPER}", f"color: {INK}",
              "font: 18px/1.65 Charter, 'Iowan Old Style', Georgia, serif", "overflow-x: clip"]),
    ("html", ["scroll-behavior: smooth"]),
    # Wide screens: the text column sits in the middle and the contents list in the left margin.
    (".page", ["display: grid", "grid-template-columns: minmax(0, 1fr) minmax(0, 44rem) minmax(0, 1fr)",
               "column-gap: 3rem", "max-width: 91rem", "margin: 0 auto", "padding: 2rem 16px 5rem",
               "box-sizing: border-box"]),
    ("main", ["grid-column: 2", "min-width: 0"]),
    ("nav.toc", ["grid-column: 1", "justify-self: start", "width: 12.5rem",
                 "position: sticky", "top: 1.5rem", "align-self: start", "max-height: calc(100vh - 3rem)",
                 "overflow-y: auto", "font: 15px/1.4 -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif",
                 "padding-top: 0.9rem"]),
    ("nav.toc p", ["margin: 0 0 0.6rem", "font-size: 13px", "letter-spacing: 0.06em", "text-transform: uppercase",
                   f"color: {INK}", "font-weight: 600"]),
    ("nav.toc ol", ["list-style: none", "margin: 0", "padding: 0"]),
    ("nav.toc a", ["display: block", "padding: 0.3rem 0 0.3rem 0.75rem", "border-left: 2px solid " + LINE,
                   "color: #3a3f4d", "text-decoration: none"]),
    ("nav.toc a", ["transition: background-color 0.15s, border-color 0.15s, color 0.15s"]),
    ("nav.toc a:hover", ["color: #1f4fa8", "border-left-color: #1f4fa8", "background: #eef2fa"]),
    ("nav.toc a.on", [f"color: {INK}", "font-weight: 600", f"border-left-color: {ACCENT}"]),
    ("nav.toc ol.sub", ["display: none", "margin: 0 0 0.25rem", "padding: 0 0 0 0.75rem"]),
    ("nav.toc li.has-sub:hover > ol.sub, nav.toc li.open > ol.sub", ["display: block"]),
    ("nav.toc ol.sub a", ["font-size: 0.92em", "padding: 0.2rem 0 0.2rem 0.75rem"]),
    ("h1[id], h2[id]", ["scroll-margin-top: 1.2rem"]),
    ("h1", ["font-size: 2.4rem", "line-height: 1.15", "margin: 0.5rem 0 0.8rem", "letter-spacing: -0.01em"]),
    ("h2", ["font-size: 1.5rem", "line-height: 1.25", "margin: 2.8rem 0 0.7rem"]),
    ("h1, h2, .stats, .links, .byline, figcaption, table, .tldr, .aside",
     ["font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif"]),
    (".dek", ["font-size: 1.2rem", f"color: {INK}", "margin: 0 0 1rem"]),
    (".byline", ["font-size: 15.5px", f"color: {INK}", "margin: 0 0 0.9rem", "line-height: 1.6"]),
    (".links", ["display: flex", "flex-wrap: wrap", "gap: 0.4rem", "margin: 0 0 1.6rem", "font-size: 15px"]),
    (".links a", ["text-decoration: none", "border: 1px solid #c4cfe6", "border-radius: 999px",
                  "padding: 0.3rem 0.85rem", "background: #fff", "color: #1f4fa8", "font-weight: 500",
                  "transition: background-color 0.15s, color 0.15s, border-color 0.15s"]),
    # The first link (the live demo) is the main action, so it is filled. Every link fills dark blue on hover.
    (".links a", ["display: inline-flex", "align-items: center", "gap: 0.45em"]),
    (".links a svg.ico", ["width: 1.05em", "height: 1.05em", "fill: currentColor", "flex: none"]),
    (".links a:first-child", ["background: #1f4fa8", "border-color: #1f4fa8", "color: #fff"]),
    (".links a:hover, .links a:focus-visible", ["background: #173d82", "border-color: #173d82", "color: #fff"]),
    (".links a:focus-visible, nav.toc a:focus-visible", ["outline: 2px solid #1f4fa8", "outline-offset: 2px"]),
    (".stats", ["display: grid", "grid-template-columns: repeat(auto-fit, minmax(9.5rem, 1fr))", "gap: 0.6rem",
                "margin: 0 0 1.6rem"]),
    (".stats div", ["background: #fff", f"border: 1px solid {LINE}", "border-radius: 8px", "padding: 0.7rem 0.8rem"]),
    (".stats b", ["display: block", "font-size: 1.15rem", f"color: {ACCENT}", "line-height: 1.25"]),
    (".stats span", ["display: block", "font-size: 13px", f"color: {MUTED}", "line-height: 1.35", "margin-top: 0.2rem"]),
    (".tldr", ["background: #f4f6fa", "border-left: 4px solid #1f4fa8", "padding: 0.4rem 1.1rem",
               "border-radius: 4px", "font-size: 16px", "margin: 0 0 1.8rem"]),
    (".aside", ["background: #fff", f"border: 1px solid {LINE}", "border-radius: 8px", "padding: 0.4rem 1.1rem",
                "font-size: 16px", "margin: 1.4rem 0"]),
    ("a", ["color: #1f4fa8", "text-underline-offset: 2px"]),
    ("main a:hover", ["color: #173d82", "text-decoration-thickness: 2px"]),
    # Figures keep to the text column, so the text inside them stays close to the body size.
    ("figure", ["margin: 1.8rem 0", "--x: 0px",
                "width: calc(100% + 2 * var(--x))", "margin-left: calc(-1 * var(--x))"]),
    ("figcaption", ["max-width: 44rem", "margin-left: var(--x)"]),
    ("figure img", ["width: 100%", "height: auto", f"border: 1px solid {LINE}", "background: #fff",
                    "border-radius: 4px"]),
    ("main p img", ["max-width: 100%", "height: auto", f"border: 1px solid {LINE}", "background: #fff",
                    "border-radius: 4px"]),
    ("figcaption", ["font-size: 16px", f"color: {INK}", "line-height: 1.5", "margin-top: 0.6rem"]),
    ("figcaption b", [f"color: {INK}"]),
    ("table", ["border-collapse: collapse", "width: 100%", "font-size: 15px", "margin: 1rem 0", "display: block",
               "overflow-x: auto", "font-variant-numeric: tabular-nums"]),
    # Figure 1: the ECG and its answer table side by side, the table in page text so it stays readable.
    (".fig-side", ["display: grid", "grid-template-columns: minmax(0, 1fr)", "gap: 1rem",
                   "align-items: center", "overflow-x: auto"]),
    (".fig-side table", ["display: table", "width: auto", "margin: 0", "font-size: 15.5px"]),
    (".fig-side td, .fig-side th", ["padding: 0.26rem 0.4rem", "white-space: nowrap"]),
    ("td.ok", ["color: #1e7a45"]),
    ("td.bad", ["color: #b3261e", "font-weight: 600"]),
    ("tr.group td", [f"border-top: 2px solid {LINE}"]),
    ("tr.total td", ["font-weight: 700", f"border-top: 2px solid {INK}"]),
    (".refs", ["font-size: 15px", "line-height: 1.5", "overflow-wrap: anywhere"]),
    (".refs li", ["margin: 0.25rem 0"]),
    ("th, td", [f"border-bottom: 1px solid {LINE}", "padding: 0.4rem 0.5rem", "text-align: left", "vertical-align: top"]),
    ("th", ["background: #f3f4f7"]),
    ("code", ["font-size: 0.85em", "background: #f1f2f5", "padding: 0.05rem 0.25rem", "border-radius: 3px",
              "overflow-wrap: anywhere"]),
    ("pre", ["background: #f1f2f5", "padding: 0.8rem 1rem", "overflow-x: auto", "border-radius: 4px",
             "font-size: 14px", "line-height: 1.45"]),
    ("pre code", ["background: none", "padding: 0"]),
    # Benchmark tables: models as rows, booktabs rules, our row tinted, the best value in each column bold.
    ("figure.bench", ["overflow-x: auto"]),
    ("table.bench", ["display: table", "width: 100%", "margin: 0", "font-size: 15px", f"border-top: 2px solid {INK}",
                     f"border-bottom: 2px solid {INK}"]),
    ("table.bench th, table.bench td", ["background: none", "padding: 0.5rem 0.55rem", "text-align: right",
                                        "white-space: nowrap", "vertical-align: top"]),
    ("table.bench thead th", ["font-weight: 600", f"border-bottom: 1px solid {INK}", "vertical-align: bottom",
                               "white-space: normal"]),
    ("table.bench .model", ["text-align: left", "font-weight: 500"]),
    ("table.bench .sub", ["display: block", "font-weight: 400", "font-size: 13px", f"color: {MUTED}"]),
    ("table.bench td.best", ["font-weight: 700"]),
    ("table.bench tr.ours th, table.bench tr.ours td", ["background: #edf3fc"]),
    ("table.bench tr.ours .model", ["font-weight: 700"]),
    ("table.bench .gap", ["text-align: left", "white-space: normal", "font-size: 15px", "min-width: 9.5rem"]),
    ("footer", ["margin-top: 3rem", "font-size: 15px", f"color: {INK}"]),
]
# From 961px to 1231px there is no room for a centred column beside the list, so list and text sit side by side.
MID = [
    (".page", ["grid-template-columns: 12.5rem minmax(0, 44rem)", "column-gap: 3.5rem", "max-width: 62rem"]),
    ("main", ["grid-column: 2"]),
    ("figure", ["width: 100%", "margin-left: 0"]),
    ("figcaption", ["margin-left: 0"]),
]
# Below 960px the contents list moves above the text and figures keep to the text width.
NARROW = [
    (".page", ["display: block"]),
    ("nav.toc", ["position: static", "max-height: none", "margin: 0 0 1.5rem", f"border: 1px solid {LINE}",
                 "border-radius: 8px", "padding: 0.8rem 1rem", "background: #fff"]),
    ("figure", ["width: 100%"]),
    (".fig-side", ["grid-template-columns: minmax(0, 1fr)"]),
]
SEP = chr(59) + " "
css = "\n".join(f"    {sel} {{ {SEP.join(decls)} }}" for sel, decls in RULES)
css += "\n    @media (max-width: 1231px) {\n" + "\n".join(
    f"      {sel} {{ {SEP.join(decls)} }}" for sel, decls in MID) + "\n    }"
css += "\n    @media (max-width: 960px) {\n" + "\n".join(
    f"      {sel} {{ {SEP.join(decls)} }}" for sel, decls in NARROW) + "\n    }"

md = markdown.Markdown(extensions=["tables", "fenced_code", "sane_lists", "md_in_html", "toc"],
                       extension_configs={"toc": {"toc_depth": "1-3"}})
body = md.convert(text)
title = re.search(r"^# (.+)$", text, re.M).group(1)


def toc_items(tokens):
    # Main sections only. A section's subsections sit in a nested list that opens on hover
    # and for the section being read (see SCRIPT).
    for tok in tokens:
        if tok["level"] == 1:
            yield f'<li><a href="#{tok["id"]}">Overview</a></li>'
            yield from toc_items(tok["children"])
            continue
        kids = tok["children"]
        if not kids:
            yield f'<li><a href="#{tok["id"]}">{tok["name"]}</a></li>'
            continue
        sub = "".join(f'<li><a href="#{k["id"]}">{k["name"]}</a></li>' for k in kids)
        yield f'<li class="has-sub"><a href="#{tok["id"]}">{tok["name"]}</a><ol class="sub">{sub}</ol></li>'


toc = "\n".join(toc_items(md.toc_tokens))
# The full report is no longer published (Dec 14), so the write-up has no footer link.
FOOTER = '<a href="writeup.html">Short write-up</a>' if args.report else ''
# Marks the section being read. Written without statement separators on purpose (JS inserts them).
SCRIPT = """
    const links = Array.from(document.querySelectorAll('nav.toc a'))
    const byId = new Map(links.map(a => [a.getAttribute('href').slice(1), a]))
    const heads = Array.from(document.querySelectorAll('main h1[id], main h2[id], main h3[id]'))
    function mark() {
      let current = heads[0]
      for (const h of heads) {
        if (h.getBoundingClientRect().top < 140) current = h
      }
      links.forEach(a => a.classList.remove('on'))
      document.querySelectorAll('nav.toc li.open').forEach(li => li.classList.remove('open'))
      const link = current && byId.get(current.id)
      if (link) {
        link.classList.add('on')
        const top = link.closest('li.has-sub')
        if (top) top.classList.add('open')
      }
    }
    document.addEventListener('scroll', mark, {passive: true})
    mark()
"""
page = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{html.escape(title)}</title>
  <meta name="description" content="Team inek[3]: Muse Glimmer 30B fine-tuned with Halo to interpret 12-lead ECG images. Not a medical device.">
  <style>
{css}
  </style>
</head>
<body>
  <div class="page">
  <nav class="toc" aria-label="Contents"><p>Contents</p><ol>
{toc}
  </ol></nav>
  <main>
{body}
    <footer>{FOOTER}</footer>
  </main>
  </div>
  <script>{SCRIPT}  </script>
</body>
</html>
"""
(here / OUT).write_text(page)
print(f"{OUT}: {len(text.split())} words, {len(figs)} figures")
