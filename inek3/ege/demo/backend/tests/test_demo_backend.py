"""Demo backend checks without a GPU. Run:

  python -I -B tests/test_demo_backend.py [--tokenizer <glimmer tokenizer.json>]

(a venv with fastapi, httpx, pillow, requests; e.g. scratchpad/venv-gradio). It starts r2-serving's stub in-process,
builds the API exactly as local_server does, and also runs the team's UNMODIFIED predict.py (subprocess, read-only
PYTHONPATH, -B) on the same gallery images, to show the demo and the eval parse the same answers.
Exit code 0 = every check passed.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BACKEND = HERE.parent
ROOT = BACKEND.parent  # research/deep/r2-demo
sys.path.insert(0, str(BACKEND))
import ecg_demo_core as core  # noqa: E402
import glimmer_serving as gs  # noqa: E402
import local_server  # noqa: E402
from inek3.ecg.report import build_question  # noqa: E402

TEAM = Path(os.environ.get("INEK3_ROOT", "/Users/egemert/Developer/halo-competition/team-repos/halo-private"))
RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(ok), detail))
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""), flush=True)


def jpeg_of(img, **kw) -> bytes:
    b = io.BytesIO()
    img.save(b, "JPEG", **kw)
    return b.getvalue()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer")
    args = ap.parse_args()
    from fastapi.testclient import TestClient
    from PIL import Image

    gallery = json.loads((ROOT / "gallery" / "gallery.json").read_text())
    sample = (ROOT / gallery["items"][0]["model_input"]).read_bytes()

    # 1. request contract identity --------------------------------------------------------------------------------
    for hr in (False, True):
        cfg = core.DemoConfig(with_heart_rate=hr)
        check(f"question == report.build_question({hr})", core.question(cfg) == build_question(hr))
        for key, name in core.MODELS.items():
            body = core.request_body(key, sample, cfg)
            check(f"body[{key},hr={hr}] == gs.ecg_request", body == gs.ecg_request(name, sample, build_question(hr)))
    body = core.request_body("ecg", sample, core.DemoConfig(True))
    check("no system message (CONTRACT v3 item 15)", [m["role"] for m in body["messages"]] == ["user"])
    check("T=0, effort low, max_tokens 1536, exact yes/no ids",
          body["temperature"] == 0 and body["reasoning_effort"] == "low" and body["max_tokens"] == 1536
          and body["logprob_token_ids"] == gs.YES_NO_TOKEN_IDS, json.dumps({k: v for k, v in body.items() if k != "messages"}))
    check("served names = CONTRACT", core.MODELS == {"base": "glimmer-base", "ecg": "ecg-lora"})

    # 2. images -----------------------------------------------------------------------------------------------------
    check("gallery JPEG passes byte for byte (as predict.py:57)", core.prepare_upload(sample, "pad") == sample)
    portrait = Image.new("RGB", (1500, 2000), "white")
    portrait.paste((255, 0, 0), (0, 0, 300, 300))  # red block top-left in stored pixels
    exif = Image.Exif()
    exif[0x0112] = 6  # "rotate 90 CW to display"
    out = Image.open(io.BytesIO(core.prepare_upload(jpeg_of(portrait, exif=exif), "pad")))
    px = out.convert("RGB").getpixel((out.width - 60, 60))
    check("EXIF-rotated phone photo -> 2016x1568, rotated before padding", out.size == (2016, 1568) and px[0] > 200 and px[1] < 80,
          f"size {out.size}, top-right pixel {px}")
    for bad, label in ((b"not an image", "junk bytes"), (b"\xff" * (9 * 1024 * 1024), "9 MB")):
        try:
            core.prepare_upload(bad)
            check(f"rejects {label}", False)
        except core.BadImage as exc:
            check(f"rejects {label}", True, str(exc))

    # 2b. cost ledger under a patched clock ----------------------------------------------------------------------
    import types

    clock = {"t": 1_765_000_000.0}  # some UTC midday
    real_time = core.time
    core.time = types.SimpleNamespace(time=lambda: clock["t"], gmtime=real_time.gmtime, strftime=real_time.strftime,
                                      monotonic=real_time.monotonic, sleep=real_time.sleep)
    try:
        L = core.Ledger({}, core.Limits(gpu_hours_per_day=3.0))
        L.gpu_started()
        clock["t"] += 600  # 10 min of boot, not yet warm
        check("ledger: boot time is counted before vLLM is ready", abs(L.gpu_seconds_today() - 600) < 1)
        L.gpu_warm(600)
        clock["t"] += 300
        L.gpu_stopped()
        check("ledger: stop folds boot + use", abs(L.gpu_seconds_today() - 900) < 1, f"{L.gpu_seconds_today():.0f}")
        L.gpu_started()  # a container that dies without its exit hook
        L.store["booting_until"] = clock["t"] + 1200
        clock["t"] += 10 * 3600  # 10 h later, same UTC day? make sure it is
        same_day = L.day_of(clock["t"]) == L.day_of(clock["t"] - 10 * 3600)
        bounded = L.gpu_seconds_today() <= 900 + 1200 + 60 + 1
        check("ledger: a dead container's time is bounded (no lock-out)", bounded and not L.resting(),
              f"{L.gpu_seconds_today():.0f}s, same day {same_day}")
        L.gpu_started()  # next boot folds the stale start in
        check("ledger: stale start folded once on next boot", abs(L.store[f"gpu_s:{L.day_of(clock['t'] - 10 * 3600)}"] - (900 + 1260)) < 2)
        clock["t"] += 86400
        L.gpu_stopped()
        check("ledger: a new UTC day starts from zero", L.gpu_seconds_today() < 1 and not L.resting(), f"{L.gpu_seconds_today():.0f}")
        L2 = core.Ledger({}, core.Limits(gpu_hours_per_day=0.3))  # 1,080 s
        L2.gpu_started(); clock["t"] += 1900  # a boot is billable for at most boot_budget_s + 60 = 1,260 s
        check("ledger: cap reached during one long boot -> resting", L2.resting(), f"{L2.gpu_seconds_today():.0f}s")
    finally:
        core.time = real_time

    # 3. API against the stub ---------------------------------------------------------------------------------------
    ns = argparse.Namespace(vllm_url=None, tokenizer=args.tokenizer, boot_seconds=1.5, scaledown_seconds=600,
                            gpu_hours_per_day=3.0, with_heart_rate="1", upload_fit="pad")
    api, ledger, events, log, url = local_server.build(ns)
    client = TestClient(api)
    h = client.get("/v1/health").json()
    check("health on load: cold, no wake", h["status"] == "cold" and events == [], h["status"])
    check("health exposes the request contract", h["request"]["max_tokens"] == 1536 and h["request"]["system_message"] is None
          and h["request"]["contract_sha"] == core.contract_summary(core.DemoConfig(True))["contract_sha"])
    b64 = base64.b64encode(sample).decode()
    r1 = client.post("/v1/read", json={"image_b64": b64})
    r2 = client.post("/v1/read", json={"image_b64": b64})
    for _ in range(6):  # a long boot: many polls must not trip the per-IP limit
        client.post("/v1/read", json={"image_b64": b64})
    check("cold read -> 503 starting, one wake for eight polls", r1.status_code == 503 and r2.status_code == 503
          and r1.json()["status"] == "starting" and events.count("wake") == 1, f"{r1.status_code}/{r2.status_code} {events}")
    time.sleep(2.0)
    r = client.post("/v1/read", json={"image_b64": b64})
    check("warm read -> 200", r.status_code == 200, str(r.status_code))
    resp = r.json()
    ok_shape = resp["schema"] == "ecg-read/v1" and set(resp["models"]) == {"base", "ecg"} and all(
        set(m["statements"]) == set(gs.STATEMENTS) and all(isinstance(s["answer"], bool) and isinstance(s["p_yes"], float)
                                                              for s in m["statements"].values())
        for m in resp["models"].values())
    check("response shape: 9 statements, bool answer + float P(yes) each", ok_shape)
    check("base reasoning kept out of content", resp["models"]["base"]["reasoning"] and "Draft:" not in resp["models"]["base"]["content"])
    check("decision agrees with P(yes) on every line", all((s["p_yes"] >= 0.5) == s["answer"] for m in resp["models"].values()
                                                           for s in m["statements"].values()))
    check("bodies sent = two, one per model", [x["model"] for x in log] == ["glimmer-base", "ecg-lora"] or
          sorted(x["model"] for x in log) == ["ecg-lora", "glimmer-base"], str([x["model"] for x in log]))
    check("bad image -> 422", client.post("/v1/read", json={"image_b64": "@@@"}).status_code == 422)
    cors = client.options("/v1/read", headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"})
    check("CORS refuses other origins", "access-control-allow-origin" not in cors.headers)
    for _ in range(4):
        client.post("/v1/read", json={"image_b64": b64})
    check("per-IP limit -> 429", client.post("/v1/read", json={"image_b64": b64}).status_code == 429)
    ledger.store[f"gpu_s:{ledger.day()}"] = 3 * 3600
    check("GPU-hours cap -> resting", client.get("/v1/health").json()["status"] == "resting"
          and client.post("/v1/wake").status_code == 429)

    # 4. demo parse == eval parse (team's unmodified predict.py against the same stub) ----------------------------
    cfg = core.DemoConfig(with_heart_rate=True)
    rows = [json.loads(l) for l in (ROOT / "gallery" / "rows.jsonl").read_text().splitlines()]
    with tempfile.TemporaryDirectory() as tmp:
        preds = []
        for model in ("glimmer-base", "ecg-lora"):  # one file per model: predict.py resumes by (ecg_id, variant, condition)
            out_path = Path(tmp) / f"preds-{model}.jsonl"
            cmd = [sys.executable, "-B", "-m", "inek3.ecg.predict", "--rows", str(ROOT / "gallery" / "rows.jsonl"),
                   "--out", str(out_path), "--base-url", url, "--model", model, "--workers", "2", "--max-tokens", "1536"]
            p = subprocess.run(cmd, cwd=tmp, env={**os.environ, "PYTHONPATH": str(TEAM)}, capture_output=True, text=True)
            check(f"predict.py ({model}) ran unmodified", p.returncode == 0, p.stderr[-300:] if p.returncode else "")
            preds += [json.loads(l) for l in out_path.read_text().splitlines()]
    key = {v: k for k, v in core.MODELS.items()}
    same, probs_close, n = 0, 0, 0
    import requests

    def post(b):
        return requests.post(url + "/chat/completions", json=b, timeout=60).json()

    for row in rows:
        jpeg = Path(json.loads(row["prompt"])[0]["content"][0]["image"]).read_bytes()
        demo = core.read_image(post, jpeg, cfg)
        for p in (x for x in preds if x["ecg_id"] == row["ecg_id"] and x["variant"] == row["variant"]):
            d = demo[key[p["model"]]]
            n += 1
            match = {k: v["answer"] for k, v in d["statements"].items()} == p["statements"] and (None if d["boxed"] is None else set(d["boxed"])) == (None if p["boxed"] is None else set(p["boxed"])) \
                and d["heart_rate"] == p["heart_rate"]
            if not match and same == n - 1:
                print("  first mismatch:", p["model"], row["ecg_id"], {k: v["answer"] for k, v in d["statements"].items()},
                      d["boxed"], d["heart_rate"], "| predict.py:", p["statements"], p["boxed"], p["heart_rate"])
            same += match
            probs_close += all(abs(d["statements"][k]["p_yes"] - p["statement_probs"][k]) < 0.02 for k in gs.STATEMENTS
                               if p["statement_probs"][k] is not None)
    check("demo parse == predict.py parse on every gallery row x model", n == 2 * len(rows) and same == n, f"{same}/{n}")
    check("demo P(yes) (exact ids) ~= predict.py P(yes) (top-5) within 0.02", probs_close == n, f"{probs_close}/{n}")

    # 5. stored/mock files ------------------------------------------------------------------------------------------
    for name in ("mock_outputs.json", "stub_outputs.json", "stored_outputs.json"):
        f = ROOT / "contract" / name
        if not f.exists():
            continue
        g = json.loads(f.read_text())["gallery"]
        good = all(it["response"]["schema"] == "ecg-read/v1" and (it["response"]["mock"] or name == "stored_outputs.json")
                   and (ROOT / it["display"]).exists() for it in g)
        check(f"{name}: schema v1, mock flag, images exist", good, f"{len(g)} items")

    failed = [r for r in RESULTS if not r[1]]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
