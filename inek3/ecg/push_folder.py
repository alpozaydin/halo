"""Upload a folder of rows files and the images they name to a dataset repo on the Hub, as it is.

    python -m inek3.ecg.push_folder --folder /mnt/halo/ecg/final --repo <org>/<name>

For the eval data: ``test.jsonl``, ``test-controls.jsonl`` and ``images/...`` keep their places, so
``run_eval --rows hf:<org>/<name>@<revision>:test.jsonl`` finds the rows and pulls only the image folders they name.
Nothing is written into the source folder. The repo is created private unless ``--public`` is given, and a short
README (``viewer: false``: these are raw files, not a table) is added when the repo has none. The token comes from
``HF_TOKEN``. A repo that already holds a root file of the same name and another size is refused: a published id is
never written twice.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

README = "README.md"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def survey(folder: Path) -> dict:
    """What ``folder`` holds: its rows files (rows and sha256 each), the file count and the bytes. Hidden files and
    folders (a ``.cache`` of an earlier upload) are left out of the upload and of the counts."""
    if not folder.is_dir():
        raise FileNotFoundError(f"{folder} is not a folder")
    files = sorted(p for p in folder.rglob("*") if p.is_file() and not any(part.startswith(".") for part in p.relative_to(folder).parts))
    rows = {}
    for path in sorted(folder.glob("*.jsonl")):
        with open(path, "rb") as f:
            rows[path.name] = {"rows": sum(1 for line in f if line.strip()), "bytes": path.stat().st_size,
                               "sha256": sha256_file(path)}
    if not rows:
        raise FileNotFoundError(f"{folder} holds no .jsonl file at its root: not a rows folder")
    return {"rows_files": rows, "files": len(files), "bytes": sum(p.stat().st_size for p in files),
            "root_sizes": {p.name: p.stat().st_size for p in files if p.parent == folder}}


def readme_text(repo: str, found: dict) -> str:
    lines = ["---", "viewer: false", "---", "", f"# {repo.split('/')[-1]}", "",
             "Rows files and the images they name, uploaded as they are. A row's image path resolves from its "
             "`images/` part on, under the rows file's folder.", ""]
    lines += [f"- `{name}`: {info['rows']:,} rows, sha256 `{info['sha256']}`" for name, info in found["rows_files"].items()]
    lines += [f"- {found['files']:,} files, {found['bytes'] / 1e9:.2f} GB in all", ""]
    return "\n".join(lines)


def push(folder: Path, repo: str, private: bool = True, api=None) -> dict:
    """Upload ``folder`` to the dataset repo ``repo`` in one commit; returns the commit and what was sent."""
    found = survey(folder)
    if api is None:
        from huggingface_hub import HfApi

        token = os.environ.get("HF_TOKEN")
        if not token:
            raise RuntimeError("HF_TOKEN is not set")
        api = HfApi(token=token)
    api.create_repo(repo, repo_type="dataset", private=private, exist_ok=True)
    held = {}
    for info in api.list_repo_tree(repo, repo_type="dataset"):
        lfs = getattr(info, "lfs", None)
        held[info.path] = getattr(lfs, "size", None) or getattr(info, "size", None)
    for name, size in found["root_sizes"].items():
        if name in held and held[name] is not None and held[name] != size:
            raise RuntimeError(f"{repo} already holds {name} with {held[name]} bytes, not {size}; refusing to replace it")
    commit = api.upload_folder(
        repo_id=repo, repo_type="dataset", folder_path=str(folder), ignore_patterns=[".*", "**/.*", ".*/**"],
        commit_message=f"Rows and images from {folder.name} ({found['files']} files)",
    )
    oid = getattr(commit, "oid", None) or str(commit)
    if README not in held and README not in found["root_sizes"]:
        commit = api.upload_file(path_or_fileobj=readme_text(repo, found).encode(), path_in_repo=README, repo_id=repo,
                                 repo_type="dataset", commit_message="README: what the files are")
        oid = getattr(commit, "oid", None) or oid
    return {"repo": repo, "commit": oid, "private": private, **{k: found[k] for k in ("rows_files", "files", "bytes")}}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folder", type=Path, required=True, help="the folder to upload, with its rows files at the root")
    ap.add_argument("--repo", required=True, help="<org>/<name>")
    ap.add_argument("--public", action="store_true", help="create the repo public; the default is private")
    a = ap.parse_args(argv)
    print(json.dumps(push(a.folder, a.repo, private=not a.public), indent=1))


if __name__ == "__main__":
    main()
