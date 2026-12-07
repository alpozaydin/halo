"""Render PTB-XL records to ECG paper images with ecg-image-kit, in parallel worker processes.

``clean`` is a plain 12-lead print (3x4 plus a lead II strip, no header, so no patient text reaches the image).
``photo`` adds creases, wrinkles, up to 5 degrees of rotation, noise and colour temperature. Each image is resized
to the training size and stored as JPEG; the kit's own PNGs run to 8 MB for the photo variant.
"""

from __future__ import annotations

import importlib
import os
import random
import sys
import tempfile
import types
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

VARIANTS = ("clean", "photo")
# Width x height; both are multiples of 28 px, one image token each, so 2016x1568 is 4,032 tokens (Glimmer's cap
# is 4,096) and 1120x868 is 1,240.
IMAGE_SIZES = {"full": (2016, 1568), "low": (1120, 868)}
JPEG_QUALITY = 92

generator = None


@dataclass(frozen=True)
class RenderJob:
    """One image to render: the WFDB record path without extension, the variant, its seed and the output file."""

    record: Path
    variant: str
    seed: int
    dest: Path
    size: tuple[int, int]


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
    gen_dir = kit_dir / "codes" / "ecg-image-generator"
    sys.path.insert(0, str(gen_dir))
    os.chdir(gen_dir)  # the kit reads config.yaml, Fonts/ and TemplateFiles/ relative to the working directory
    generator = importlib.import_module("gen_ecg_image_from_data")  # importable only after the path and cwd above


def _render(job: RenderJob) -> Path:
    if job.dest.exists():
        return job.dest
    with tempfile.TemporaryDirectory() as tmp:
        argv = ["-i", f"{job.record}.dat", "-hea", f"{job.record}.hea", "-o", tmp, "-se", str(job.seed), "-st", "-1"]
        if job.variant == "photo":
            argv += ["--wrinkles", "--augment", "-rot", "5", "--store_config", "1"]  # the kit's augment path needs a config dict
        args = generator.get_parser().parse_args(argv)
        random.seed(args.seed)
        generator.run_single_file(args)
        pngs = sorted(Path(tmp).glob("*.png"))
        if not pngs:
            raise RuntimeError(f"ecg-image-kit rendered no image for {job.record} ({job.variant})")
        page = Image.open(pngs[-1]).convert("RGBA")
        flat = Image.new("RGB", page.size, "white")
        flat.paste(page, mask=page.getchannel("A"))
        job.dest.parent.mkdir(parents=True, exist_ok=True)
        partial = job.dest.with_suffix(".part")
        flat.resize(job.size, Image.Resampling.LANCZOS).save(partial, "JPEG", quality=JPEG_QUALITY)
        partial.rename(job.dest)
    return job.dest


def render_all(jobs: list[RenderJob], kit_dir: Path, workers: int) -> Iterator[Path]:
    """Render ``jobs`` in ``workers`` processes, yielding each written image in job order; existing images are kept."""
    kit_dir = kit_dir.resolve()
    if not (kit_dir / "codes" / "ecg-image-generator").is_dir():
        raise FileNotFoundError(f"{kit_dir} is not an ecg-image-kit checkout (no codes/ecg-image-generator)")
    with ProcessPoolExecutor(max_workers=workers, initializer=_install_generator, initargs=(kit_dir,)) as pool:
        yield from pool.map(_render, jobs, chunksize=4)

