"""Run the demo API locally, exactly as modal_app.api builds it, against r2-serving's CPU stub of vLLM/Glimmer.

The GPU is simulated: a wake marks the "container" started and warm after --boot-seconds. Every request body still
comes from ecg_demo_core.read_image -> request_body (the eval's body), and every reply goes through parse_answer and
predict.resolve_statement_probs, so the page sees the real response shape (with invented stub answers).

  python -I local_server.py --port 8770 --boot-seconds 12 --with-heart-rate 1 [--tokenizer tokenizer.json]
  then open the page with ?endpoint=http://127.0.0.1:8770
Needs fastapi, uvicorn, pillow, requests (e.g. scratchpad/venv-gradio).
"""

from __future__ import annotations

import argparse
import socket
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ecg_demo_core as core  # noqa: E402  (also puts r2-serving and the team repo on sys.path)
import glimmer_serving as gs  # noqa: E402


def start_stub(tokenizer: str | None) -> str:
    import requests
    import stub_server  # r2-serving

    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    argv = ["--port", str(port), "--lora-name", gs.LORA_NAME] + (["--tokenizer", tokenizer] if tokenizer else [])
    threading.Thread(target=stub_server.main, args=(argv,), daemon=True).start()
    for _ in range(200):
        try:
            if requests.get(f"http://127.0.0.1:{port}/health", timeout=1).status_code == 200:
                return f"http://127.0.0.1:{port}/v1"
        except requests.RequestException:
            time.sleep(0.05)
    raise RuntimeError("stub did not start")


def build(args) -> tuple:
    import requests

    url = args.vllm_url or start_stub(args.tokenizer)
    session = requests.Session()
    log: list[dict] = []  # what the GPU side received, for tests (bodies without image bytes)

    def post(body: dict) -> dict:
        log.append({k: v for k, v in body.items() if k != "messages"} | {"n_messages": len(body["messages"])})
        r = session.post(url + "/chat/completions", json=body, timeout=120)
        r.raise_for_status()
        return r.json()

    cfg = core.DemoConfig(with_heart_rate=args.with_heart_rate == "1", with_measurements=args.with_measurements == "1",
                          upload_fit=args.upload_fit)
    store: dict = {}
    ledger = core.Ledger(store, core.Limits(gpu_hours_per_day=args.gpu_hours_per_day))
    events: list[str] = []

    def wake_fn() -> None:  # stands in for Reader.ping.spawn(): returns at once, "boots" in the background
        events.append("wake")
        ledger.gpu_started()

        def boot():
            time.sleep(args.boot_seconds)
            ledger.gpu_warm(args.scaledown_seconds)

        threading.Thread(target=boot, daemon=True).start()

    def read_fn(jpeg: bytes) -> dict:
        events.append("read")
        out = core.read_image(post, jpeg, cfg)
        ledger.gpu_warm(args.scaledown_seconds)
        return out

    api = core.make_api(cfg=cfg, read_fn=read_fn, wake_fn=wake_fn, ledger=ledger, allow_origin_regex=r"http://(127\.0\.0\.1|localhost)(:\d+)?",
                         mock_backend=args.vllm_url is None)  # stub answers are invented: the page must stamp them
    return api, ledger, events, log, url


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--vllm-url", help="an OpenAI-compatible base URL; default: start r2-serving's stub in-process")
    ap.add_argument("--tokenizer", help="Glimmer tokenizer.json for exact stub tokens")
    ap.add_argument("--boot-seconds", type=float, default=12)
    ap.add_argument("--scaledown-seconds", type=int, default=600)
    ap.add_argument("--gpu-hours-per-day", type=float, default=3.0)
    ap.add_argument("--with-heart-rate", choices=("0", "1"), required=True)
    ap.add_argument("--with-measurements", choices=("0", "1"), default="1",
                    help="answer format (b), the shipped adapter's and the eval rows' (build_dataset --measurement-lines)")
    ap.add_argument("--upload-fit", choices=("pad", "stretch"), default="pad")
    args = ap.parse_args(argv)
    import uvicorn

    api, *_ , url = build(args)
    print(f"demo API on http://127.0.0.1:{args.port}  (model server: {url})", flush=True)
    uvicorn.run(api, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
