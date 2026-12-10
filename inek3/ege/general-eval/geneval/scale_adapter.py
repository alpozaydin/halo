"""Write a copy of a PEFT LoRA adapter whose update is scaled by s (WiSE-FT-style interpolation toward the base).

A LoRA layer adds (lora_alpha / r) * B A x (or lora_alpha / sqrt(r) under use_rslora); both are linear in lora_alpha,
so multiplying lora_alpha (and every alpha_pattern entry) by s gives  W = W0 + s * dW  with the weights untouched.
vLLM reads lora_alpha from adapter_config.json, so the scaled copy serves with no other change.

    python -m geneval.scale_adapter --adapter path/to/adapter --scale 0.75 --out path/to/adapter-s075

Serve several scales at once with repeated --lora-modules (raise --max-loras), then run
`python -m geneval.run --model ecg-lora-s075 ...` per scale, alongside the ECG eval at the same scales.
If a scale is chosen this way, the scaling step is part of the recipe: commit this script and the chosen s.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def scale_adapter(src: Path, dst: Path, s: float) -> dict:
    if not (src / "adapter_config.json").exists():
        raise SystemExit(f"{src} has no adapter_config.json")
    if dst.exists():
        raise SystemExit(f"{dst} exists; choose a new directory")
    shutil.copytree(src, dst)
    cfg_path = dst / "adapter_config.json"
    cfg = json.loads(cfg_path.read_text())
    before = cfg["lora_alpha"]
    def scaled(v):
        x = v * s
        return int(x) if float(x).is_integer() else x

    cfg["lora_alpha"] = scaled(before)
    if cfg.get("alpha_pattern"):
        cfg["alpha_pattern"] = {k: scaled(v) for k, v in cfg["alpha_pattern"].items()}
    cfg_path.write_text(json.dumps(cfg, indent=2))
    (dst / "SCALED_FROM.json").write_text(json.dumps({"source": str(src), "scale": s, "lora_alpha_before": before,
                                                      "lora_alpha_after": cfg["lora_alpha"]}, indent=2))
    return cfg


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", required=True, type=Path)
    ap.add_argument("--scale", required=True, type=float)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    if not 0 < a.scale <= 1.5:
        raise SystemExit("scale must be in (0, 1.5]")
    cfg = scale_adapter(a.adapter, a.out, a.scale)
    print(f"wrote {a.out}: lora_alpha {cfg['lora_alpha']} (r={cfg.get('r')}, rslora={cfg.get('use_rslora', False)})")


if __name__ == "__main__":
    main()
