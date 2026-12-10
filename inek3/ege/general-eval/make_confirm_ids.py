"""Write the item-id folder for the CONFIRM stage (stage B) of the full-run general check.

Screen stage (stage A) = the quick tier of MATH-500 (250) and BFCL (400): `--tier quick --benches math500,bfcl`.
It contains the 115-item slices of every earlier card (they were `--tier quick --limit 115`).
Confirm stage (stage B) = items no screen ever saw for math500 and bfcl, plus benches the screen never ran:
  math500  full minus quick (250)
  bfcl     400 of (full minus quick), stratified by category (geneval.data.limit_items, limit_seed 0)
  gsm8k, mmlu_pro, mmlu   the quick tier (400 / 420 / 285)
  ifeval   the full set (541)
Output: <out>/<bench>.jsonl with one {"id": ...} per line, the format geneval.run --ids-from reads (run.py:32).
Run from inek3/ege/general-eval in an environment with the harness's requirements (it loads the pinned data), then
put the folder on the Volume:
    python3 make_confirm_ids.py --out ids-confirm-v1
    modal volume put halo-runs ids-confirm-v1 /geneval/ids/confirm-v1
The ids depend only on the harness's tiers and seeds, never on a model's answers.
"""
import argparse, json, sys
from pathlib import Path

def main(argv=None, load_items=None, benches=None, limit_items=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--bfcl-n", type=int, default=400)
    a = ap.parse_args(argv)
    if load_items is None:
        sys.path.insert(0, ".")
        from geneval.config import BENCHES as benches
        from geneval.data import load_items, limit_items
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    plan = {"math500": "complement", "bfcl": "complement", "gsm8k": "quick", "mmlu_pro": "quick", "mmlu": "quick",
            "ifeval": "full"}
    report = {}
    for name, how in plan.items():
        b = benches[name]
        full = load_items(b, "full"); full_ids = {it.id for it in full}
        if how == "full":
            ids = [it.id for it in full]
        elif how == "quick":
            ids = [it.id for it in load_items(b, "quick")]
            missing = set(ids) - full_ids
            if missing:  # --tier full + --ids-from would silently drop these: refuse instead
                raise SystemExit(f"{name}: {len(missing)} quick ids are not in the full tier; use --tier quick for it")
        else:
            screen = {it.id for it in load_items(b, "quick")}
            rest = [it for it in full if it.id not in screen]
            if name == "bfcl":
                rest = limit_items(rest, a.bfcl_n, name, 0)
            ids = [it.id for it in rest]
            assert not (set(ids) & screen)
        (out / f"{name}.jsonl").write_text("".join(json.dumps({"id": i}) + "\n" for i in ids))
        report[name] = {"how": how, "n": len(ids)}
    (out / "README.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    return report

if __name__ == "__main__":
    main()
