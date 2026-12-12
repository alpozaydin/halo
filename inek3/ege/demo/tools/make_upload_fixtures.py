"""Write the test photos tools/shoot.mjs uploads (and tests/upload.test.mjs reads with EXIF_FIXTURES) into <out>.

- exif-o1.jpg .. exif-o8.jpg: one gallery page (gallery/display/892-photo.jpg, scaled to 2016x1568) with a red mark
  at its top-left, stored so that EXIF Orientation N turns it upright (the inverse of PIL's exif_transpose step).
  PIL's exif_transpose of every file gives the same upright page; the script checks that.
- sideways-no-exif.jpg: the page turned 90 degrees anticlockwise in a portrait file with no tag, as some phone
  photos are saved (4 of 87 D0 phone photos in fold 9).
- blank-page.jpg: a 3024x4032 photo of blank off-white paper.
- phone.heic: exif-o1.jpg as HEIC, via macOS `sips` (skipped elsewhere); Chrome cannot decode it.

  python -I -B make_upload_fixtures.py <out>
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

HERE = Path(__file__).resolve().parent
T = Image.Transpose
# Applied to the upright page to get the stored pixels: the inverse of exif_transpose's step for each orientation.
STORE = {1: None, 2: T.FLIP_LEFT_RIGHT, 3: T.ROTATE_180, 4: T.FLIP_TOP_BOTTOM, 5: T.TRANSPOSE, 6: T.ROTATE_90,
         7: T.TRANSVERSE, 8: T.ROTATE_270}


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    page = Image.open(HERE.parent / "gallery" / "display" / "892-photo.jpg").convert("RGB").resize((2016, 1568), Image.LANCZOS)
    ImageDraw.Draw(page).rectangle([0, 0, 160, 160], fill=(220, 0, 0))
    for o, op in STORE.items():
        exif = Image.Exif()
        exif[0x0112] = o
        exif[0x010F] = "TestCam"
        path = out / f"exif-o{o}.jpg"
        (page if op is None else page.transpose(op)).save(path, "JPEG", quality=90, exif=exif.tobytes())
        back = ImageOps.exif_transpose(Image.open(path))
        assert back.size == (2016, 1568) and back.getpixel((40, 40))[0] > 180, (o, back.size, back.getpixel((40, 40)))
    page.transpose(T.ROTATE_90).save(out / "sideways-no-exif.jpg", "JPEG", quality=90)
    Image.new("RGB", (3024, 4032), (246, 245, 242)).save(out / "blank-page.jpg", "JPEG", quality=90)
    if shutil.which("sips"):
        subprocess.run(["sips", "-s", "format", "heic", str(out / "exif-o1.jpg"), "--out", str(out / "phone.heic")],
                       check=True, capture_output=True)
    print("wrote", sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main()
