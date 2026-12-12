"""Research-post charts. Plain on purpose: white, greys, hairlines.
Color has one job: orange = our model. Nothing else in a chart is colored.

    from research_fig import *
    use()
"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).parent

INK, INK2, MUTED, FAINT = "#1A1A1A", "#555555", "#6E6E6E", "#A6A6A6"
GRID, AXIS = "#EBEBEB", "#C8C8C8"
OURS = "#E8590C"                       # the only brand color
OURS_LIGHT = "#F6B48E"                 # our earlier checkpoint
GREYS = ["#333333", "#8C8C8C", "#BDBDBD"]   # baseline, comparator 2, comparator 3
BAR = "#D9D9D9"
RAMP = LinearSegmentedColormap.from_list("grey", ["#FFFFFF", "#E6E6E6", "#BDBDBD", "#8C8C8C", "#4D4D4D"])
LW_OURS, LW_OTHER = 2.2, 1.2


def use():
    for f in (HERE / "fonts").glob("*.ttf"):
        font_manager.fontManager.addfont(str(f))
    plt.style.use(HERE / "research_post.mplstyle")


def line(ax, x, y, name, ours=False, color=None, lo=None, hi=None, fmt="{:.1f}", dy=0):
    """Line + optional 95% CI band + direct label at the end ('name  value'). No legend."""
    c = OURS if ours else (color or GREYS[0])
    if lo is not None:
        ax.fill_between(x, lo, hi, color=c, alpha=0.14 if ours else 0.10, lw=0, zorder=1)
    ax.plot(x, y, color=c, lw=LW_OURS if ours else LW_OTHER, zorder=3 if ours else 2)
    ax.annotate(f"{name}  {fmt.format(y[-1])}", (x[-1], y[-1]), xytext=(6, dy), textcoords="offset points",
                va="center", fontsize=9, color=INK if ours else INK2,
                fontweight="semibold" if ours else "normal", annotation_clip=False)


def ref(ax, y, text, below=False):
    """Dashed reference line (baseline, human), labelled at the left edge."""
    ax.axhline(y, color=FAINT, lw=0.8, ls=(0, (3, 3)), zorder=1)
    ax.annotate(text, (0, y), xycoords=("axes fraction", "data"), xytext=(2, -3 if below else 3),
                textcoords="offset points", ha="left", va="top" if below else "bottom", fontsize=8, color=MUTED)


def dot_whisker(ax, names, vals, lo, hi, ours, fmt="{:.1f}", better="lower"):
    """Ranked dots with 95% CI whiskers; ours (index or set) in orange."""
    ours = {ours} if isinstance(ours, int) else set(ours)
    order = list(np.argsort(vals) if better == "lower" else np.argsort(vals)[::-1])
    for r, i in enumerate(order):
        mine = i in ours
        c = OURS if mine else GREYS[0]
        ax.plot([lo[i], hi[i]], [r, r], color=c if mine else FAINT, lw=1.4, solid_capstyle="butt", zorder=2)
        ax.plot([vals[i]], [r], "o", color=c, ms=6 if mine else 4.5, zorder=3)
        ax.annotate(fmt.format(vals[i]), (hi[i], r), xytext=(5, 0), textcoords="offset points", va="center",
                    fontsize=8.5, color=INK if mine else INK2, fontweight="semibold" if mine else "normal")
    ax.set_yticks(range(len(names)), [names[i] for i in order])
    for t, i in zip(ax.get_yticklabels(), order):
        t.set_color(INK if i in ours else INK2)
        t.set_fontweight("semibold" if i in ours else "normal")
    ax.set_ylim(len(names) - 0.5, -0.5)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", labelsize=9.5)


def heat(ax, data, rows, cols, fmt="{:.1f}", flag=None, vmin=None, vmax=None):
    """Grey grid with values in cells; flag=(r, c) outlines one cell (the one the caption talks about)."""
    vmin = np.nanmin(data) if vmin is None else vmin
    vmax = np.nanmax(data) if vmax is None else vmax
    ax.imshow(data, cmap=RAMP, vmin=vmin, vmax=vmax, aspect="auto")
    for r in range(data.shape[0]):
        for c in range(data.shape[1]):
            v = data[r, c]
            ax.text(c, r, fmt.format(v), ha="center", va="center", fontsize=8.5,
                    color="#FFFFFF" if v > vmin + 0.62 * (vmax - vmin) else INK)
    if flag is not None:
        r, c = flag
        ax.add_patch(plt.Rectangle((c - .48, r - .48), .96, .96, fill=False, ec=OURS, lw=1.8, zorder=5))
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(rows)), rows)
    ax.xaxis.tick_top()
    for s in ax.spines.values():
        s.set_visible(False)
    ax.grid(False)


def segments(ax, rows, parts, ours_row=None, total_fmt="{:.0f} ms", seg_min=62):
    """Stacked anatomy bar: one row per system, stages labelled inside, total at the end.
    Stages are greys; the row for our system uses orange tints."""
    greys = ["#BDBDBD", "#8C8C8C", "#E0E0E0", "#EDEDED"]
    oranges = ["#F6B48E", OURS, "#FBD9C4", "#EDEDED"]
    for r, (name, vals) in enumerate(zip(rows, parts)):
        left = 0
        pal = oranges if r == ours_row else greys
        for (seg, v), c in zip(vals.items(), pal):
            ax.barh(r, v, left=left, height=0.5, color=c, edgecolor="#FFFFFF", linewidth=1.5)
            if v >= seg_min:
                ax.text(left + v / 2, r, f"{seg} {v:.0f}", ha="center", va="center", fontsize=8,
                        color="#FFFFFF" if c in (OURS, "#8C8C8C") else INK)
            left += v
        ax.annotate(total_fmt.format(left), (left, r), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK, fontweight="semibold" if r == ours_row else "normal")
    ax.set_yticks(range(len(rows)), rows)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", labelsize=9.5)


def waveform_svg(samples, width=300, height=28, color="#8C8C8C", bars=90):
    """Thin waveform as an inline SVG string for audio examples."""
    s = np.abs(np.asarray(samples, dtype=float))
    amp = np.array([c.max() if len(c) else 0 for c in np.array_split(s, bars)])
    amp = amp / (amp.max() or 1)
    bw = width / bars
    rects = "".join(f'<rect x="{i * bw:.1f}" y="{(height - max(1, a * height)) / 2:.1f}" width="{bw * 0.5:.1f}" '
                    f'height="{max(1, a * height):.1f}"/>' for i, a in enumerate(amp))
    return (f'<svg class="wave" viewBox="0 0 {width} {height}" width="100%" height="{height}" '
            f'preserveAspectRatio="none" fill="{color}" aria-hidden="true">{rects}</svg>')
