"""Write contract/stub_outputs.json: the gallery read through the full demo path (ecg_demo_core.read_image ->
request_body, the eval's request -> r2-serving's stub vLLM -> report.parse_answer, predict.resolve_statement_probs,
parse_measurements). Same loop as modal_app.store_gallery, with the stub in place of the GPU. The answers are the
stub's invented ones (mock: true; its LoRA abstains on the blank and the dark hard image by an invented rule); this file
proves the plumbing, mock_outputs.json exercises the page, stored_outputs.json will hold the real model.

The 2016x1568 model inputs are not in the repo (only display and thumb copies): ecg_demo_core.gallery_inputs finds
them (<demo>/<model_input>, else where gallery/rows.jsonl names them) and checks each against gallery.json's sha256.

  python -I -B make_stub_outputs.py --with-heart-rate 1 [--tokenizer tokenizer.json]
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "backend"))
import ecg_demo_core as core  # noqa: E402
import local_server  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-heart-rate", choices=("0", "1"), required=True)
    ap.add_argument("--with-measurements", choices=("0", "1"), default="1", help="answer format (b), the eval's")
    ap.add_argument("--tokenizer")
    args = ap.parse_args()
    import requests

    url = local_server.start_stub(args.tokenizer)
    cfg = core.DemoConfig(with_heart_rate=args.with_heart_rate == "1", with_measurements=args.with_measurements == "1")
    root = HERE.parent
    inputs = core.gallery_inputs(root / "gallery" / "gallery.json")  # hash-checked; see its docstring for where
    items = []
    for it in json.loads((root / "gallery" / "gallery.json").read_text())["items"]:
        jpeg = core.prepare_upload(inputs[it["id"]])  # byte-for-byte for 2016x1568 JPEGs
        reads = core.read_image(lambda b: requests.post(url + "/chat/completions", json=b, timeout=60).json(), jpeg, cfg)
        ref = None if it["reference"] is None else {**it["reference"], "ecg_id": it["ecg_id"], "variant": it["kind"]}
        items.append({**{k: it[k] for k in ("id", "title", "kind", "ecg_id", "display", "thumb", "sha256")},
                      "response": core.response(reads, cfg, mock=True, stored={"source": "r2-serving stub_server"},
                                                reference=ref)})
    out = root / "contract" / "stub_outputs.json"
    out.write_text(json.dumps({"note": "STUB. Real request path, invented answers.", "gallery": items}, indent=1))
    print(f"wrote {out}: {len(items)} items")


if __name__ == "__main__":
    main()
