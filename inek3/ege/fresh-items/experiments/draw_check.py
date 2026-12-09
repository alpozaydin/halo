import argparse, hashlib, sys, platform, types
for name in ("numpy", "PIL"):  # render.py imports these; the draw never uses them
    try:
        __import__(name)
    except ImportError:
        m = types.ModuleType(name); m.Image = None; sys.modules[name] = m
sys.path.insert(0, "/private/tmp/claude-501/s/393081859589/scratchpad/r2gen/checkout")
from pathlib import Path
from inek3.ecg.labels import load_records
from inek3.ecg.build_dataset import select_records
recs = load_records(Path("/private/tmp/claude-501/s/393081859589/scratchpad/dl-ptbxl-meta"))
out = []
for seed in (4242, 7, 123456):
    ns = argparse.Namespace(split="test", only_ecg_ids=None, exclude_ecg_ids=None, heart_rates=None, limit=300, seed=seed)
    ids = [r.ecg_id for r in select_records(recs, ns)]
    out.append(hashlib.sha256(str(ids).encode()).hexdigest()[:16])
print(platform.python_version(), platform.machine(), out)
