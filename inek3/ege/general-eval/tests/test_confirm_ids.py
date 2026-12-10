"""The confirm stage's item ids: never an item the screen saw, the planned sizes, and a refusal on quick ids missing
from the full tier (``--tier full --ids-from`` would drop them silently)."""
import json
from types import SimpleNamespace

import pytest

import make_confirm_ids as M

NAMES = ("math500", "bfcl", "gsm8k", "mmlu_pro", "mmlu", "ifeval")


def _fake(full_n=20, quick_n=8, broken=None):
    benches = {n: SimpleNamespace(name=n) for n in NAMES}

    def load_items(b, tier):
        n = full_n if tier == "full" else quick_n
        ids = [f"{b.name}-{i}" for i in range(n)]
        if tier == "quick" and b.name == broken:
            ids[0] = f"{b.name}-not-in-full"
        return [SimpleNamespace(id=i) for i in ids]

    def limit_items(items, n, bench, seed):
        return sorted(items, key=lambda it: it.id)[:n]

    return dict(load_items=load_items, benches=benches, limit_items=limit_items)


def test_confirm_ids_skip_screen_items_and_keep_sizes(tmp_path):
    rep = M.main(["--out", str(tmp_path), "--bfcl-n", "5"], **_fake())
    ids = {n: [json.loads(x)["id"] for x in (tmp_path / f"{n}.jsonl").read_text().splitlines()] for n in NAMES}
    screen = {f"{n}-{i}" for n in ("math500", "bfcl") for i in range(8)}
    assert not (set(ids["math500"]) | set(ids["bfcl"])) & screen
    assert len(ids["math500"]) == 12 and len(ids["bfcl"]) == 5
    assert len(ids["gsm8k"]) == 8 and len(ids["mmlu_pro"]) == 8 and len(ids["mmlu"]) == 8 and len(ids["ifeval"]) == 20
    assert rep["math500"] == {"how": "complement", "n": 12}
    assert json.loads((tmp_path / "README.json").read_text())["ifeval"]["how"] == "full"


def test_quick_ids_missing_from_full_are_refused(tmp_path):
    with pytest.raises(SystemExit, match="gsm8k: 1 quick ids are not in the full tier"):
        M.main(["--out", str(tmp_path)], **_fake(broken="gsm8k"))
