"""Where the harness finds its two outside inputs, wherever this folder is copied (stdlib only).

r3 fix: r2 hard-coded the layout research/deep/r2-geneval/ (``parents[2] / "r2-serving"``, ``parents[4]`` for the
project root). A copy one level deeper (research/deep/r3/rerun/geneval-v3/) or the pushed copy on halo-private
(inek3/ege/general-eval/) then failed to import glimmer_serving, or skipped the Halo-template tests silently. Alp hit
the same class of problem on Modal and set HALO_DIR/GLIMMER_SERVING_DIR by hand (runner-launch-fixes.patch).

Order: the environment variable first (GLIMMER_SERVING_DIR, HALO_DIR), then the nearest ancestor folder that holds
the expected file. Nothing is guessed: a miss returns None and the caller says what it searched.
"""

from __future__ import annotations

import os
from pathlib import Path

SERVING_FILE = "glimmer_serving.py"
# research/deep layout: r2-serving/ is a sibling of r2-geneval/. Pushed layout (halo-private ege/research 6df7d7af):
# inek3/ege/general-eval/ next to inek3/ege/research/serving-code/glimmer_serving.py.
SERVING_RELS = ("r2-serving", "research/deep/r2-serving", "research/serving-code")
# research/deep layout: ROOT/team-repos/halo-private. Pushed layout: the harness lives INSIDE the Halo fork, so the
# repo root itself (an ancestor holding jinja-templates/) is the Halo dir.
HALO_RELS = ("team-repos/halo-private", ".")
TEMPLATE_REL = "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"


def find_up(start: Path, rels: tuple[str, ...], must_contain: str = "") -> Path | None:
    """The first ``<ancestor>/<rel>`` (closest ancestor first) that exists and holds ``must_contain``."""
    start = Path(start).resolve()
    for anc in (start, *start.parents):
        for rel in rels:
            p = anc / rel
            if p.exists() and (not must_contain or (p / must_contain).exists()):
                return p
    return None


def serving_dir(start: Path | None = None, environ: dict | None = None) -> Path | None:
    env = os.environ if environ is None else environ
    if env.get("GLIMMER_SERVING_DIR"):
        p = Path(env["GLIMMER_SERVING_DIR"])
        return p if (p / SERVING_FILE).exists() else None
    return find_up(start or Path(__file__).parent, SERVING_RELS, SERVING_FILE)


def halo_dir(start: Path | None = None, environ: dict | None = None) -> Path | None:
    env = os.environ if environ is None else environ
    if env.get("HALO_DIR"):
        p = Path(env["HALO_DIR"])
        return p if (p / TEMPLATE_REL).exists() else None
    return find_up(start or Path(__file__).parent, HALO_RELS, TEMPLATE_REL)


def project_root(start: Path | None = None) -> Path | None:
    """The folder that holds team-repos/ (the halo-competition root), if any."""
    p = find_up(start or Path(__file__).parent, ("team-repos",))
    return p.parent if p else None
