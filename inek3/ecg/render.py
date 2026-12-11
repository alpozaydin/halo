"""Render PTB-XL records to ECG paper images with ecg-image-kit, in parallel worker processes.

``clean`` is a plain 12-lead print (3x4 plus a lead II strip, no header, so no patient text reaches the image).
``photo`` adds creases, wrinkles, up to 5 degrees of rotation, noise and colour temperature. ``phone`` takes the clean
print and photographs it with our own seeded pipeline (``negatives.photograph``: tilt and keystone onto a desk, uneven
light, sensor noise) plus a little defocus and a phone-grade JPEG, the artefacts the kit does not draw. Each image is
resized to the training size and stored as JPEG; the kit's own PNGs run to 8 MB for the photo variant. ``bw`` (eval
only) prints in black and white. Every variant can take another lead layout than 3x4 (``LAYOUT_FLAGS``).

The kit seeds only Python's ``random`` from ``-se``; its wrinkle quilting and bernoulli draws use numpy's global
generator and its ``--augment`` uses imgaug's, which round 1 measured as not reproducible under one seed
(``research/02-rendering/exp_kit_checks.out.json``). Both are seeded here from the job's seed.
"""

from __future__ import annotations

import importlib
import io
import os
import random
import sys
import tempfile
import types
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

VARIANTS = ("clean", "photo", "phone")
EVAL_VARIANTS = ("bw",)  # black-and-white prints (thermal, fax); build_dataset refuses them for the train split
# The kit flags of each variant. clean and phone draw the plain page; phone photographs it after the kit.
VARIANT_FLAGS = {
    "clean": (),
    "photo": ("--wrinkles", "--augment", "-rot", "5", "--store_config", "1"),  # augment needs the stored config
    "phone": (),
    "bw": ("--random_bw", "1"),
}
# Lead layouts. 3x4 (four columns and a lead II strip) is the kit's default, which every render so far used. At the
# pinned kit a --full_mode that names no lead falls back to the record's first lead (extract_leads.get_paper_ecg),
# so 6x2 and 12x1 still carry a full-length lead I strip.
DEFAULT_LAYOUT = "3x4"
LAYOUT_FLAGS = {
    "3x4": (),
    "6x2": ("--num_columns", "2", "--full_mode", "None"),
    "12x1": ("--num_columns", "1", "--full_mode", "None"),
}
# Width x height; both are multiples of 28 px, one image token each, so 2016x1568 is 4,032 tokens (Glimmer's cap
# is 4,096) and 1120x868 is 1,240.
IMAGE_SIZES = {"full": (2016, 1568), "low": (1120, 868)}
JPEG_QUALITY = 92

generator = None
imgaug = None  # imported once per worker in _install_generator, so the first job is seeded too


# What _render seeds before each image: fresh.py refuses photo renders from a module without it.
RENDER_SEEDING = ("random", "numpy", "imgaug", "sorted-listdir")


@dataclass(frozen=True)
class RenderJob:
    """One image to render: WFDB record path without extension, variant, seed, output file, size and lead layout."""

    record: Path
    variant: str
    seed: int
    dest: Path
    size: tuple[int, int]
    layout: str = DEFAULT_LAYOUT


def row_variant(variant: str, layout: str) -> str:
    """The variant a row and its image folder name: the render variant, then the layout when it is not the default."""
    return variant if layout == DEFAULT_LAYOUT else f"{variant}-{layout}"


def kit_argv(job: RenderJob, out_dir: str) -> list[str]:
    """The kit's command line for ``job``: input, output and seed, then its variant's and its layout's flags."""
    return ["-i", f"{job.record}.dat", "-hea", f"{job.record}.hea", "-o", out_dir, "-se", str(job.seed), "-st", "-1",
            *VARIANT_FLAGS[job.variant], *LAYOUT_FLAGS[job.layout]]


def _install_generator(kit_dir: Path) -> None:
    """Import the kit's generator once per worker. Handwriting is never drawn, so its tensorflow import is stubbed."""
    global generator
    stub_pkg = types.ModuleType("HandwrittenText")
    stub_mod = types.ModuleType("HandwrittenText.generate")

    def _no_handwriting(*_args, **_kwargs):
        raise RuntimeError("handwriting is disabled in this renderer")

    stub_mod.get_handwritten = _no_handwriting
    sys.modules["HandwrittenText"] = stub_pkg
    sys.modules["HandwrittenText.generate"] = stub_mod
    # The kit draws a font (unused without a header) and a wrinkle texture with random.choice(os.listdir(...)). Directory
    # order differs between filesystems (APFS, ext4, overlayfs), so the same seed would pick another texture elsewhere
    # (patch 0001, ege/research). Only this worker process sees the sorted listdir.
    if not getattr(os.listdir, "_inek3_sorted", False):
        unsorted_listdir = os.listdir

        def sorted_listdir(path="."):
            return sorted(unsorted_listdir(path))

        sorted_listdir._inek3_sorted = True
        os.listdir = sorted_listdir
    gen_dir = kit_dir / "codes" / "ecg-image-generator"
    sys.path.insert(0, str(gen_dir))
    os.chdir(gen_dir)  # the kit reads config.yaml, Fonts/ and TemplateFiles/ relative to the working directory
    generator = importlib.import_module("gen_ecg_image_from_data")  # importable only after the path and cwd above
    global imgaug
    try:  # whether the kit imports it at module level or lazily inside augment, seed the one module object
        imgaug = importlib.import_module("imgaug")
    except ImportError:
        imgaug = None


def flatten_on_white(image: Image.Image) -> Image.Image:
    """``image`` laid on a white page through its alpha channel, as RGB; an image without alpha keeps its pixels."""
    page = image.convert("RGBA")
    flat = Image.new("RGB", page.size, "white")
    flat.paste(page, mask=page.getchannel("A"))
    return flat


def _render(job: RenderJob) -> Path:
    if job.dest.exists():
        return job.dest
    with tempfile.TemporaryDirectory() as tmp:
        args = generator.get_parser().parse_args(kit_argv(job, tmp))
        random.seed(args.seed)
        np.random.seed(job.seed % 2**32)  # the kit's quilting and bernoulli draws
        if imgaug is not None:  # the kit's --augment draws from imgaug's global generator
            imgaug.random.seed(job.seed % 2**32)
        generator.run_single_file(args)
        pngs = sorted(Path(tmp).glob("*.png"))
        if not pngs:
            raise RuntimeError(f"ecg-image-kit rendered no image for {job.record} ({job.variant})")
        flat = flatten_on_white(Image.open(pngs[-1]))
        if job.variant == "phone":
            flat = _phone(flat, job.seed)
        job.dest.parent.mkdir(parents=True, exist_ok=True)
        partial = job.dest.with_suffix(".part")
        flat.resize(job.size, Image.Resampling.LANCZOS).save(partial, "JPEG", quality=JPEG_QUALITY)
        partial.rename(job.dest)
    return job.dest


def _phone(page: Image.Image, seed: int) -> Image.Image:
    """The clean print as a phone photo: our seeded desk/tilt/light/noise pipeline, defocus up to 0.25 mm on paper
    (the round-1 readable limit for morphology is 0.5 mm), and a JPEG round trip at quality 55 to 90."""
    from inek3.ecg.negatives import PAGE_WIDTH_MM, photograph  # local: render workers import the kit first

    rng = np.random.default_rng([seed, 7])
    blur_mm = rng.uniform(0.0, 0.25)
    if blur_mm > 0.02:
        page = page.filter(ImageFilter.GaussianBlur(radius=blur_mm * page.width / PAGE_WIDTH_MM))
    shot = photograph(page, rng)
    buffer = io.BytesIO()
    shot.save(buffer, "JPEG", quality=int(rng.integers(55, 91)))
    return Image.open(io.BytesIO(buffer.getvalue())).convert("RGB")


def render_all(jobs: list[RenderJob], kit_dir: Path, workers: int) -> Iterator[Path]:
    """Render ``jobs`` in ``workers`` processes, yielding each written image in job order; existing images are kept."""
    kit_dir = kit_dir.resolve()
    if not (kit_dir / "codes" / "ecg-image-generator").is_dir():
        raise FileNotFoundError(f"{kit_dir} is not an ecg-image-kit checkout (no codes/ecg-image-generator)")
    with ProcessPoolExecutor(max_workers=workers, initializer=_install_generator, initargs=(kit_dir,)) as pool:
        yield from pool.map(_render, jobs, chunksize=4)

