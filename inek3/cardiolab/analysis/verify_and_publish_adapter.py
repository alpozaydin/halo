#!/usr/bin/env python3
"""Verify a trained CardioLab v4 PEFT LoRA adapter (728 LM-only tensors, 0 vision leaks, finite nonzero updates)
and optionally publish to `alpozaydin/inek3-stage2-rl` with a model card."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def verify_adapter_dir(adapter_dir: Path) -> dict[str, Any]:
    import torch
    from safetensors import safe_open

    cfg_path = adapter_dir / "adapter_config.json"
    weights_path = adapter_dir / "adapter_model.safetensors"
    if not cfg_path.exists() or not weights_path.exists():
        raise FileNotFoundError(f"Missing adapter files in {adapter_dir}")

    acfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    lora_a_norms: list[float] = []
    lora_b_norms: list[float] = []
    vision_keys: list[str] = []
    nonfinite_keys: list[str] = []
    total_params = 0
    tensor_count = 0

    with safe_open(str(weights_path), framework="pt", device="cpu") as f:
        keys = sorted(f.keys())
        tensor_count = len(keys)
        for k in keys:
            if "vision" in k.lower() or "projector" in k.lower() or "multi_modal" in k.lower():
                vision_keys.append(k)
            t = f.get_tensor(k)
            total_params += t.numel()
            if not torch.isfinite(t).all().item():
                nonfinite_keys.append(k)
            norm = float(t.float().norm().item())
            if ".lora_A." in k:
                lora_a_norms.append(norm)
            elif ".lora_B." in k:
                lora_b_norms.append(norm)

    nonzero_b = sum(1 for n in lora_b_norms if n > 0.0)
    report = {
        "adapter_dir": str(adapter_dir),
        "r": acfg.get("r"),
        "lora_alpha": acfg.get("lora_alpha"),
        "base_model_name_or_path": acfg.get("base_model_name_or_path"),
        "tensor_count": tensor_count,
        "expected_tensor_count": 728,
        "lora_a_count": len(lora_a_norms),
        "lora_b_count": len(lora_b_norms),
        "nonzero_lora_b_count": nonzero_b,
        "total_trainable_params": total_params,
        "vision_leak_keys": vision_keys,
        "nonfinite_keys": nonfinite_keys,
        "lora_b_norm_min": round(min(lora_b_norms), 6) if lora_b_norms else 0.0,
        "lora_b_norm_mean": round(sum(lora_b_norms) / max(1, len(lora_b_norms)), 6),
        "lora_b_norm_max": round(max(lora_b_norms), 6) if lora_b_norms else 0.0,
        "file_size_mb": round(weights_path.stat().st_size / (1024 * 1024), 2),
        "passed": (
            tensor_count == 728
            and len(lora_a_norms) == 364
            and len(lora_b_norms) == 364
            and nonzero_b == 364
            and len(vision_keys) == 0
            and len(nonfinite_keys) == 0
        ),
    }
    return report


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--adapter-dir", required=True)
    p.add_argument("--out-json", required=True)
    p.add_argument("--publish-repo", default="", help="Optional HF repo_id e.g. alpozaydin/inek3-stage2-rl")
    p.add_argument("--readme-path", default="", help="Optional README.md model card to upload alongside adapter")
    args = p.parse_args()

    adapter_dir = Path(args.adapter_dir)
    report = verify_adapter_dir(adapter_dir)
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise SystemExit("Adapter verification FAILED!")

    if args.publish_repo:
        from huggingface_hub import HfApi, get_token

        tok = get_token()
        api = HfApi(token=tok)
        assert api.whoami().get("name") == "alpozaydin"
        api.create_repo(repo_id=args.publish_repo, repo_type="model", private=True, exist_ok=True)
        for fname in ("adapter_model.safetensors", "adapter_config.json"):
            fpath = adapter_dir / fname
            api.upload_file(
                path_or_fileobj=str(fpath),
                path_in_repo=fname,
                repo_id=args.publish_repo,
                repo_type="model",
                commit_message=f"Upload verified CardioLab-Forensics v4 LM-only LoRA adapter ({adapter_dir.name})",
            )
        if args.readme_path and Path(args.readme_path).exists():
            api.upload_file(
                path_or_fileobj=args.readme_path,
                path_in_repo="README.md",
                repo_id=args.publish_repo,
                repo_type="model",
                commit_message="Update CardioLab-Forensics v4 model card with held-out real-ECG results",
            )
        print(f"Published verified adapter to https://huggingface.co/{args.publish_repo}")


if __name__ == "__main__":
    main()
