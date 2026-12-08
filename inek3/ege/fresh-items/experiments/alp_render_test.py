"""Seeding test of Alp's inek3/ecg/render.py (imported read-only from team-repos). Usage:
python alp_render_test.py <outdir> <workers> <variant> <ecg_id,ecg_id,...> [seed]"""
import hashlib, sys, json, time, os
if os.environ.get("R2_REVERSE_LISTDIR"):  # perturb directory order (as another filesystem would); spawned workers re-import this module
    _real_listdir = os.listdir
    os.listdir = lambda path=".": sorted(_real_listdir(path), reverse=True)
from pathlib import Path
import os; sys.path.insert(0, os.environ.get("INEK3_ROOT", "/Users/egemert/Developer/halo-competition/team-repos/halo-private"))
from inek3.ecg.render import RenderJob, render_all, IMAGE_SIZES
KIT = Path("/private/tmp/claude-501/s/393081859589/scratchpad/dl-ecg-image-kit/ecg-image-kit")
PTB = Path("/private/tmp/claude-501/s/393081859589/scratchpad/r2gen/ptbxl")
def main():
    out, workers, variant, ids = Path(sys.argv[1]).resolve(), int(sys.argv[2]), sys.argv[3], [int(x) for x in sys.argv[4].split(",")]
    seed = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    jobs = []
    for i in ids:
        folder = f"{(i // 1000) * 1000:05d}"
        jobs.append(RenderJob(record=PTB / "records500" / folder / f"{i:05d}_hr", variant=variant,
                              seed=seed * 1_000_000 + i, dest=out / variant / f"{i}.jpg", size=IMAGE_SIZES["full"]))
    t = time.time()
    paths = list(render_all(jobs, KIT, workers))
    el = time.time() - t
    res = {p.stem: hashlib.sha256(p.read_bytes()).hexdigest()[:16] for p in paths}
    print(json.dumps({"variant": variant, "workers": workers, "seconds": round(el, 2), "hashes": res}))

if __name__ == "__main__":
    main()
