"""Demo backend checks without a GPU. Run:

  python -I -B tests/test_demo_backend.py [--tokenizer <glimmer tokenizer.json>]

(a venv with fastapi, httpx, pillow, requests; e.g. scratchpad/venv-gradio). It starts r2-serving's stub in-process,
builds the API exactly as local_server does, and also runs the team's UNMODIFIED predict.py (subprocess, read-only
PYTHONPATH, -B) with run_eval's settings on the same gallery images, to show the demo and the eval parse the same
answers. The body itself is compared with the eval's in tests/test_eval_request.py.
The gallery's 2016x1568 model inputs are not in the repo (only display and thumb copies): they are read where
gallery/rows.jsonl names them, and synthetic pages of that size stand in when they are not on this machine.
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
from inek3.ecg import predict  # noqa: E402
from inek3.ecg.report import ABSTAIN_PREFIX, ABSTAIN_REASONS, build_question  # noqa: E402

TEAM = core.TEAM_ROOT  # the inek3 the demo imports, so predict.py below is the same checkout
RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(ok), detail))
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""), flush=True)


def jpeg_of(img, **kw) -> bytes:
    b = io.BytesIO()
    img.save(b, "JPEG", **kw)
    return b.getvalue()


def synthetic_page(seed: int) -> bytes:
    """A 2016x1568 JPEG q92 with trace-like lines: the size and quality of a gallery model input."""
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (2016, 1568), "white")
    draw = ImageDraw.Draw(img)
    for y in range(100 + 7 * seed, 1568, 250):
        draw.line([(x, y + (35 if (x + 13 * seed) % 170 < 10 else 0)) for x in range(0, 2016, 6)], fill="black", width=3)
    return jpeg_of(img, quality=92)


def gallery_inputs(gallery: dict) -> list[tuple[dict, bytes, bool]]:
    """(row, model input bytes, found) per gallery row: the file rows.jsonl or gallery.json names, else synthetic."""
    rows = [json.loads(l) for l in (ROOT / "gallery" / "rows.jsonl").read_text().splitlines() if l.strip()]
    by_id = {it["ecg_id"]: ROOT / it["model_input"] for it in gallery["items"] if it.get("ecg_id") is not None}
    out = []
    for i, row in enumerate(rows):
        named = Path(json.loads(row["prompt"])[0]["content"][0]["image"])
        found = next((p for p in (named, by_id.get(row["ecg_id"])) if p is not None and p.is_file()), None)
        out.append((row, found.read_bytes() if found else synthetic_page(i), found is not None))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer")
    args = ap.parse_args()
    from fastapi.testclient import TestClient
    from PIL import Image

    gallery = json.loads((ROOT / "gallery" / "gallery.json").read_text())
    inputs = gallery_inputs(gallery)
    sample = inputs[0][1]
    n_real = sum(found for _, _, found in inputs)
    print(f"model inputs: {n_real} of {len(inputs)} gallery renders found, {len(inputs) - n_real} synthetic", flush=True)

    # 1. request = the eval's (format (b), forced route, run_eval's defaults); full diff in test_eval_request.py ------
    cfg = core.DemoConfig(with_heart_rate=True)
    check("question == report.build_question(True, with_measurements=True) (format (b))",
          core.question(cfg) == build_question(True, with_measurements=True))
    check("DemoConfig defaults to format (b)", core.DemoConfig(with_heart_rate=True).with_measurements is True)
    body = core.request_body("ecg", sample, cfg)
    check("no system message (CONTRACT v3 item 15)", [m["role"] for m in body["messages"]] == ["user"])
    check("image part = predict._image_part, then the question",
          body["messages"][0]["content"] == [predict._image_part(sample), {"type": "text", "text": core.question(cfg)}])
    fields = {k: v for k, v in body.items() if k not in ("messages", "model")}
    check("T=0, max_tokens 1536, top_logprobs 20, seed 0, effort low + answer_route user as template kwargs",
          fields == {"temperature": 0, "max_tokens": 1536, "logprobs": True, "top_logprobs": predict.TOP_LOGPROBS,
                     "seed": 0, "chat_template_kwargs": {"reasoning_effort": "low", "answer_route": "user"}},
          json.dumps(fields))
    check("served names = CONTRACT", core.MODELS == {"base": "glimmer-base", "ecg": "ecg-lora"})
    argv = gs.serve_argv("/root/halo", "/adapter", chat_template="/root/inek3/ecg/muse-glimmer-ecg-route.jinja")
    check("server argv uses the eval's route template", argv[argv.index("--chat-template") + 1].endswith(
        "muse-glimmer-ecg-route.jinja") and gs.serve_argv("/h")[gs.serve_argv("/h").index("--chat-template") + 1]
          == "/h/" + gs.HALO_TEMPLATE)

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
                            gpu_hours_per_day=3.0, with_heart_rate="1", with_measurements="1", upload_fit="pad")
    api, ledger, events, log, url = local_server.build(ns)
    client = TestClient(api)
    h = client.get("/v1/health").json()
    check("health on load: cold, no wake", h["status"] == "cold" and events == [], h["status"])
    check("health exposes the request contract", h["request"]["max_tokens"] == 1536 and h["request"]["system_message"] is None
          and h["request"]["answer_route"] == "user" and h["request"]["with_measurements"] is True
          and h["request"]["with_heart_rate"] is True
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
    check("forced route: no reasoning turn for either model, no draft lines in content",
          all(m["reasoning"] is None and "Draft:" not in m["content"] for m in resp["models"].values()))
    meas_ok = all(m["measurements"]["heart_rate_bpm"] == m["heart_rate"] is not None
                  and m["measurements"]["p_waves"] in ("present", "absent")
                  and isinstance(m["measurements"]["qrs_duration_ms"], float)
                  and isinstance(m["measurements"]["qrs_axis_deg"], float) for m in resp["models"].values())
    check("measurement lines read for both models (heart rate, P waves, QRS duration, QRS axis)", meas_ok,
          json.dumps({k: m["measurements"] for k, m in resp["models"].items()}))
    check("decision agrees with P(yes) on every line", all((s["p_yes"] >= 0.5) == s["answer"] for m in resp["models"].values()
                                                           for s in m["statements"].values()))
    check("bodies sent = two, one per model", [x["model"] for x in log] == ["glimmer-base", "ecg-lora"] or
          sorted(x["model"] for x in log) == ["ecg-lora", "glimmer-base"], str([x["model"] for x in log]))
    # A phone photo of a blank sheet (portrait, off-white): padded, sent, and the stub's LoRA abstains (invented rule).
    blank_photo = jpeg_of(Image.new("RGB", (1500, 2000), (246, 245, 242)), quality=90)
    rb = client.post("/v1/read", json={"image_b64": base64.b64encode(blank_photo).decode()})
    mb = rb.json()["models"] if rb.status_code == 200 else {}
    check("blank photo -> the LoRA's 'Unreadable:' line reaches the page, the base reads",
          rb.status_code == 200 and mb["ecg"]["abstained"] and not mb["base"]["abstained"]
          and mb["ecg"]["abstain_line"] == f"{ABSTAIN_PREFIX} {ABSTAIN_REASONS['no_ecg']}"
          and mb["base"]["abstain_line"] is None and mb["ecg"]["boxed"] == []
          and all(s["answer"] is None and s["p_yes"] is None for s in mb["ecg"]["statements"].values())
          and mb["ecg"]["measurements"] == dict.fromkeys(mb["ecg"]["measurements"]),
          json.dumps({k: (m["abstain_line"], m["boxed"]) for k, m in mb.items()}) if mb else str(rb.status_code))
    import stub_server  # noqa: E402  (on sys.path through local_server)
    check("stub's abstention text = report.ABSTAIN_PREFIX/ABSTAIN_REASONS",
          stub_server.ABSTAIN_PREFIX == ABSTAIN_PREFIX
          and all(ABSTAIN_REASONS[k] == v for k, v in stub_server.ABSTAIN_REASONS.items()))
    check("abstain_line drops list markers and bold", core.abstain_line("- **Unreadable:** no 12-lead ECG is visible in this image.\n\\boxed{}")
          == "Unreadable: no 12-lead ECG is visible in this image." and core.abstain_line("SR: yes") is None)
    check("bad image -> 422", client.post("/v1/read", json={"image_b64": "@@@"}).status_code == 422)
    cors = client.options("/v1/read", headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"})
    check("CORS refuses other origins", "access-control-allow-origin" not in cors.headers)
    for _ in range(4):
        client.post("/v1/read", json={"image_b64": b64})
    check("per-IP limit -> 429", client.post("/v1/read", json={"image_b64": b64}).status_code == 429)
    ledger.store[f"gpu_s:{ledger.day()}"] = 3 * 3600
    check("GPU-hours cap -> resting", client.get("/v1/health").json()["status"] == "resting"
          and client.post("/v1/wake").status_code == 429)

    # 4. demo parse == eval parse (team's unmodified predict.py, run_eval's flags, against the same stub) ----------
    cfg = core.DemoConfig(with_heart_rate=True)
    with tempfile.TemporaryDirectory() as tmp:
        # The gallery rows, asking the eval rows' question (format (b)) about the model inputs found above.
        rows, lines = [], []
        for row, jpeg, _ in inputs:
            img = Path(tmp) / "images" / f"{row['ecg_id']}-{row['variant']}.jpg"
            img.parent.mkdir(exist_ok=True)
            img.write_bytes(jpeg)
            conv = json.loads(row["prompt"])
            conv[0]["content"] = [{"type": "image", "image": str(img)}, {"type": "text", "text": core.question(cfg)}]
            rows.append({**row, "prompt": json.dumps(conv)})
            lines.append(json.dumps(rows[-1]) + "\n")
        rows_path = Path(tmp) / "rows.jsonl"
        rows_path.write_text("".join(lines))
        preds = []
        for model in ("glimmer-base", "ecg-lora"):  # one file per model: predict.py resumes by (ecg_id, variant, condition)
            out_path = Path(tmp) / f"preds-{model}.jsonl"
            cmd = [sys.executable, "-B", "-m", "inek3.ecg.predict", "--rows", str(rows_path), "--out", str(out_path),
                   "--base-url", url, "--model", model, "--workers", "2", "--conditions", "image", "--seed", "0",
                   "--reasoning-effort", "low", "--max-tokens", "1536", "--answer-route", "user"]  # run_eval's flags
            p = subprocess.run(cmd, cwd=tmp, env={**os.environ, "PYTHONPATH": str(TEAM)}, capture_output=True, text=True)
            check(f"predict.py ({model}) ran unmodified", p.returncode == 0, p.stderr[-300:] if p.returncode else "")
            preds += [json.loads(l) for l in out_path.read_text().splitlines()]
    key = {v: k for k, v in core.MODELS.items()}
    same, probs_close, n, n_abstained = 0, 0, 0, 0
    import requests

    def post(b):
        return requests.post(url + "/chat/completions", json=b, timeout=60).json()

    for row, (_, jpeg, _) in zip(rows, inputs):
        demo = core.read_image(post, core.prepare_upload(jpeg, cfg.upload_fit), cfg)
        for p in (x for x in preds if x["ecg_id"] == row["ecg_id"] and x["variant"] == row["variant"]):
            d = demo[key[p["model"]]]
            n += 1
            match = {k: v["answer"] for k, v in d["statements"].items()} == p["statements"] and (None if d["boxed"] is None else set(d["boxed"])) == (None if p["boxed"] is None else set(p["boxed"])) \
                and d["heart_rate"] == p["heart_rate"] and (d["heart_rate"] is not None or d["abstained"]) \
                and d["abstained"] == p["abstained"]
            n_abstained += p["abstained"]
            if not match and same == n - 1:
                print("  first mismatch:", p["model"], row["ecg_id"], {k: v["answer"] for k, v in d["statements"].items()},
                      d["boxed"], d["heart_rate"], "| predict.py:", p["statements"], p["boxed"], p["heart_rate"])
            same += match
            if p["abstained"]:  # no statement lines: both readers must give None everywhere
                probs_close += all(p["statement_probs"][k] is None and d["statements"][k]["p_yes"] is None for k in gs.STATEMENTS)
            else:
                probs_close += all(p["statement_probs"][k] is not None and d["statements"][k]["p_yes"] is not None
                                   and abs(d["statements"][k]["p_yes"] - p["statement_probs"][k]) < 1e-4 for k in gs.STATEMENTS)
    check("demo parse == predict.py parse on every gallery row x model", n == 2 * len(rows) and same == n, f"{same}/{n}")
    check("the cross-check included an abstention (the stub LoRA on the hard image)", n_abstained >= 1, f"{n_abstained}")
    check("demo P(yes) == predict.py P(yes) (same reader, top_logprobs 20; demo rounds to 4 places)", probs_close == n,
          f"{probs_close}/{n}")

    # 5. stored/mock files ------------------------------------------------------------------------------------------
    try:
        found = core.gallery_inputs(ROOT / "gallery" / "gallery.json")
        check("store_gallery's inputs: all 8 found and hash-checked before any GPU call", len(found) == 8, f"{len(found)}")
    except FileNotFoundError as exc:  # not on this machine: the check cannot run here (no synthetic stand-in for hashes)
        print("SKIP store_gallery inputs:", exc)
    try:
        core.gallery_inputs(ROOT / "gallery" / "gallery.json", model_dir=Path(tempfile.gettempdir()) / "no-such-dir")
        bad_dir_ok = True  # found elsewhere: a wrong --model-dir does not hide the right files
    except FileNotFoundError:
        bad_dir_ok = False
    check("a wrong --model-dir falls back to the files rows.jsonl names", bad_dir_ok or not (ROOT / "gallery" / "rows.jsonl").is_file())
    for name in ("mock_outputs.json", "stub_outputs.json", "stored_outputs.json"):
        f = ROOT / "contract" / name
        if not f.exists():
            continue
        g = json.loads(f.read_text())["gallery"]
        good = all(it["response"]["schema"] == "ecg-read/v1" and (it["response"]["mock"] or name == "stored_outputs.json")
                   and (ROOT / it["display"]).exists() for it in g)
        check(f"{name}: schema v1, mock flag, images exist", good, f"{len(g)} items")
        reads = [m for it in g for m in it["response"]["models"].values()]
        fmt_b = all(it["response"]["request"]["answer_route"] == "user" and it["response"]["request"]["with_measurements"]
                    and it["response"]["request"]["seed"] == 0 for it in g) and all(
            m["reasoning"] is None and ("abstain_line" in m) and (m["abstained"] or m["measurements"]["heart_rate_bpm"] is not None)
            for m in reads)
        n_abs = sum(m["abstained"] for m in reads)
        check(f"{name}: format (b) answers under the forced route, measurements read, abstentions present", fmt_b and
              (n_abs >= 1 or name == "stored_outputs.json"), f"{len(reads)} reads, {n_abs} abstained")

    failed = [r for r in RESULTS if not r[1]]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
