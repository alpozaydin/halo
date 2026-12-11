"""Upload one checkpoint of a LoRA run to a model repo on the Hub: what a server or a merge reads, not the optimizer.

    python -m inek3.ecg.push_adapter --folder /mnt/halo/checkpoints/full-la-meas-lora/checkpoint-1640 --repo <org>/<name>

Uploaded: the adapter weights and config, the tokenizer, processor and chat template the run saved with them, the
model card and ``trainer_state.json`` (the run's loss log). Left out: ``optimizer.pt``, ``scheduler.pt`` and
``rng_state.pth``, which only a resume of the run reads. The repo is created private unless ``--public`` is given.
The token comes from ``HF_TOKEN``. A repo that already holds other adapter weights is refused: a published id is
never written twice.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

WEIGHTS = "adapter_model.safetensors"
CONFIG = "adapter_config.json"
UPLOADED = (WEIGHTS, CONFIG, "README.md", "chat_template.jinja", "tokenizer.json", "tokenizer_config.json",
            "processor_config.json", "special_tokens_map.json", "trainer_state.json")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def files_to_upload(folder: Path) -> list[str]:
    """The names in ``UPLOADED`` that ``folder`` holds; the weights and the config must be there, and the config must
    name its base model by a Hub id, since a local path means nothing to another machine."""
    for name in (WEIGHTS, CONFIG):
        if not (folder / name).is_file():
            raise FileNotFoundError(f"{folder / name} is missing: {folder} is not an adapter checkpoint")
    base = json.loads((folder / CONFIG).read_text()).get("base_model_name_or_path") or ""
    if base.startswith(("/", ".", "~")) or base.count("/") != 1:
        raise ValueError(f"{CONFIG} names the base model {base!r}, which is not a Hub id (org/name)")
    return [name for name in UPLOADED if (folder / name).is_file()]


def push(folder: Path, repo: str, private: bool = True, api=None) -> dict:
    """Upload ``folder``'s adapter files to the model repo ``repo``; returns the repo's commit and the weights' hash."""
    names = files_to_upload(folder)
    if api is None:
        from huggingface_hub import HfApi

        token = os.environ.get("HF_TOKEN")
        if not token:
            raise RuntimeError("HF_TOKEN is not set")
        api = HfApi(token=token)
    weights_sha = sha256_file(folder / WEIGHTS)
    api.create_repo(repo, repo_type="model", private=private, exist_ok=True)
    held = {info.path: info for info in api.list_repo_tree(repo, repo_type="model")}
    if WEIGHTS in held:
        held_sha = getattr(getattr(held[WEIGHTS], "lfs", None), "sha256", None)
        if held_sha != weights_sha:
            raise RuntimeError(f"{repo} already holds other adapter weights (sha256 {held_sha}); refusing to replace them")
    commit = api.upload_folder(
        repo_id=repo, repo_type="model", folder_path=str(folder), allow_patterns=names,
        commit_message=f"Adapter {folder.name} ({WEIGHTS} sha256 {weights_sha[:16]})",
    )
    return {"repo": repo, "commit": getattr(commit, "oid", None) or str(commit), "files": names,
            "weights_sha256": weights_sha, "private": private}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folder", type=Path, required=True, help="a checkpoint folder of the run")
    ap.add_argument("--repo", required=True, help="<org>/<name>")
    ap.add_argument("--public", action="store_true", help="create the repo public; the default is private")
    a = ap.parse_args(argv)
    print(json.dumps(push(a.folder, a.repo, private=not a.public), indent=1))


if __name__ == "__main__":
    main()
