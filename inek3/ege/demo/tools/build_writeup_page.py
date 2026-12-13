"""Build the full technical report, report.html, from the team repo's writeup/draft.md.

It uses the same layout as the short write-up (contents list on the left), so this script only calls
build_blog_page.py with --report. Run from the demo folder:

    uv run --no-project --with markdown python tools/build_writeup_page.py <inek3-halo>/writeup
"""
import subprocess
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
sys.exit(subprocess.call([sys.executable, str(here / "build_blog_page.py"), *sys.argv[1:], "--report"]))
