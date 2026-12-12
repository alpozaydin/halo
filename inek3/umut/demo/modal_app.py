"""Live ECG reader on Modal: the page, its API and one GPU class, on one address.

    MODAL_PROFILE=<workspace> modal run inek3/umut/demo/modal_app.py::check     # one GPU boot: cold start + stored test ECGs
    MODAL_PROFILE=<workspace> modal deploy inek3/umut/demo/modal_app.py         # https://<workspace>--ecg-reader.modal.run

Little here is new. The request, the parsing, the cost ledger and the HTTP API are Ege's
inek3/ege/demo/backend/ecg_demo_core.py, unchanged, and the Reader follows his backend/modal_app.py. What differs:

- The model server is started with the launch line of inek3/ecg/serve.sh (the line the fold-10 test ran with).
  The two served names change to the ones ecg_demo_core asks for, and --max-num-seqs 16 shortens the boot.
- Weights come from the team Volume, mounted read-only: the Hub cache that the eval jobs filled and the shipped
  checkpoint folder. Nothing is downloaded and no token is needed.
- The web function also serves the page in web/, so the page and the API share one origin.
- Visitors are told apart by X-Forwarded-For for the per-address limit (behind Modal's proxy every request would
  otherwise count as one address).

Pieces
- Reader (GPU, one container at most, scale to zero): vLLM with base Glimmer and our LoRA, answers through
  ecg_demo_core.read_image (the eval's request body for both models).
- web (CPU, ASGI): GET /v1/health never wakes the GPU; POST /v1/wake and POST /v1/read start it when cold and answer
  503 "starting" until vLLM is up. Everything else is a file of the page.
- Cost guard: one GPU container at most, ecg_demo_core.Limits (GPU-hours, wakes and reads per day, reads per
  address per minute), and the workspace budget as the backstop.

Uploads are passed to the model in memory and are not written anywhere; vLLM does not log request bodies.
"""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

import modal

APP_NAME = "ecg-reader"
# The cheapest GPU the model fits on ($2.69 an hour against $7.49 for the test run's B200). Measured with ``check`` on
# Dec 13, stored answers that come back letter for letter, adapter and base of 8 each: B200 7 and 7, A100-80GB 7 and 5,
# H200 5 and 4. The test run's own seeds agree on about 87% to 89%. The adapter's one difference on B200 and A100 is
# the same line, which the test run's seed 1 also wrote. A read takes about 8 s here, about 4.5 s on a B200.
GPU = os.environ.get("ECG_DEMO_GPU") or "A100-80GB"
SCALEDOWN_S = 6 * 60
STARTUP_TIMEOUT_S = 20 * 60

# inek3/modal/ecg_pipeline.py and inek3/ecg/serve.sh: the image and the weights the fold-10 test used.
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
GLIMMER = "meta-models/Muse-Glimmer-30B"
GLIMMER_REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"
ROUTE_TEMPLATE = "inek3/ecg/muse-glimmer-ecg-route.jinja"
MOUNT = "/mnt/halo"
CACHE = "/cache"  # vLLM's compile and autotune caches, kept between boots
ADAPTER_DIR = f"{MOUNT}/checkpoints/full-la-meas-lora/checkpoint-1640"  # the shipped adapter, as pushed to the Hub
ALLOW_ORIGINS = r"https://([a-z0-9-]+\.)*(hf\.space|huggingface\.co)|http://(127\.0\.0\.1|localhost)(:\d+)?"

# ecg_demo_core.DemoConfig.from_env reads these in both containers. The two switches equal the build flags of the
# adapter's training rows (answer format (b), heart rate asked as a measurement), as in tools/build_recorded_gallery.py.
DEMO_ENV = {
    "ECG_WITH_HEART_RATE": "1",
    "ECG_WITH_MEASUREMENTS": "1",
    "ECG_UPLOAD_FIT": "pad",
    "ECG_ADAPTER_ID": "inek3/inek3-ecg-glimmer-lora",
    "ECG_ADAPTER_REVISION": "e5860d2c32fda767572d2746a0c390ab9d49109b",
    "ECG_GPU_HOURS_PER_DAY": os.environ.get("ECG_GPU_HOURS_PER_DAY") or "1",  # Alp's decision of Dec 13 (D25); about $2.7 a day at most on an A100-80GB
    "ECG_DEMO_GPU": GPU,  # so the container's log line names the GPU it runs on
}

# Files of the repo that both containers need under /root: the destination, then where it lives in the repo.
FILES = {
    "glimmer_serving.py": "inek3/ege/research/serving-code/glimmer_serving.py",
    "ecg_demo_core.py": "inek3/ege/demo/backend/ecg_demo_core.py",
    "inek3/__init__.py": "inek3/__init__.py",
    "inek3/ecg/__init__.py": "inek3/ecg/__init__.py",
    "inek3/ecg/labels.py": "inek3/ecg/labels.py",
    "inek3/ecg/report.py": "inek3/ecg/report.py",
    "inek3/ecg/predict.py": "inek3/ecg/predict.py",
    ROUTE_TEMPLATE: ROUTE_TEMPLATE,
    "web/upload.js": "inek3/ege/demo/upload.js",
    "web/contract/stored_outputs.json": "inek3/ege/demo/contract/stored_outputs.json",
}
DIRS = {
    "web": "inek3/umut/demo/web",
    "web/gallery/display": "inek3/ege/demo/gallery/display",
    "web/gallery/thumb": "inek3/ege/demo/gallery/thumb",
}
# Inside a container Modal imports this file from /root, where the files already sit at their destinations.
REPO = Path(__file__).resolve().parents[3] if modal.is_local() else Path("/root")


def _source(dst: str, src: str) -> Path:
    return REPO / (src if modal.is_local() else dst)


def _with_files(image: modal.Image) -> modal.Image:
    for dst, src in FILES.items():
        image = image.add_local_file(_source(dst, src), f"/root/{dst}")
    for dst, src in DIRS.items():
        image = image.add_local_dir(_source(dst, src), f"/root/{dst}")
    return image


serve_image = _with_files(
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])
    # The two commands of ecg_pipeline.serve_image: the image has python3 only, and Modal's client needs its own
    # dependencies inside it.
    .run_commands('command -v python >/dev/null 2>&1 || ln -s "$(command -v python3)" /usr/local/bin/python')
    .run_commands(f"python -m pip install --no-cache-dir --break-system-packages modal=={modal.__version__}")
    # The Hub cache on the Volume is read-only here, so only the cache of downloaded files points at it and the
    # Hub client is offline. Everything else Hugging Face code writes goes to the container's own disk.
    .env({**DEMO_ENV, "HF_HUB_CACHE": f"{MOUNT}/hf/hub", "HF_HUB_OFFLINE": "1", "VLLM_SERVER_DEV_MODE": "0",
          "VLLM_CACHE_ROOT": f"{CACHE}/vllm"})
)
web_image = _with_files(
    # requests: ecg_demo_core imports inek3.ecg.predict, which imports it at module level
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install("fastapi==0.165.2", "pillow==12.3.0", "requests==2.32.5")
    .env(DEMO_ENV)
)

app = modal.App(APP_NAME)
weights = modal.Volume.from_name("halo-runs").read_only()
cache = modal.Volume.from_name("ecg-reader-cache", create_if_missing=True, version=2)
state = modal.Dict.from_name("ecg-reader-state", create_if_missing=True)


def _limits():
    import ecg_demo_core as core

    return core.Limits(gpu_hours_per_day=float(os.environ["ECG_GPU_HOURS_PER_DAY"]))


def serve_argv() -> list[str]:
    """The launch line of inek3/ecg/serve.sh with an adapter. Two things differ: the served names, and
    ``--max-num-seqs 16`` in place of vLLM's default. That flag sets how many requests run at once, not what the
    model computes; with the default, vLLM captures CUDA graphs for batch sizes up to 512, which took about two of
    the five minutes of the first measured boot. ``check`` verifies that the answers stay the stored ones."""
    import glimmer_serving as gs

    return ["vllm", "serve", GLIMMER, "--revision", GLIMMER_REVISION, "--served-model-name", gs.BASE_NAME,
            "--chat-template", f"/root/{ROUTE_TEMPLATE}", "--max-model-len", "8192",
            "--limit-mm-per-prompt", '{"image": 1}', "--reasoning-parser", "muse_glimmer",
            "--tool-call-parser", "muse_glimmer", "--port", "8000", "--max-num-seqs", "16",
            "--enable-lora", "--max-loras", "1", "--max-lora-rank", "64",
            "--lora-modules", f"{gs.LORA_NAME}={ADAPTER_DIR}"]


@app.cls(image=serve_image, gpu=GPU, volumes={MOUNT: weights, CACHE: cache}, max_containers=1, min_containers=0,
         scaledown_window=SCALEDOWN_S, startup_timeout=STARTUP_TIMEOUT_S, timeout=10 * 60)
@modal.concurrent(max_inputs=8)
class Reader:
    @modal.enter()
    def start(self) -> None:
        import requests

        import ecg_demo_core as core

        self.core = core
        self.cfg = core.DemoConfig.from_env()
        self.session = requests.Session()
        self.ledger = core.Ledger(state, _limits())
        self.ledger.gpu_started()  # before loading: boot time and failed boots count against the daily cap
        t0 = time.monotonic()
        self.proc = subprocess.Popen(serve_argv(), cwd="/root")
        while True:
            if self.proc.poll() is not None:
                raise RuntimeError(f"vllm serve exited with {self.proc.returncode}")
            if time.monotonic() - t0 > STARTUP_TIMEOUT_S - 60:
                raise RuntimeError("vLLM did not answer /health in time")
            try:
                if self.session.get("http://127.0.0.1:8000/health", timeout=2).status_code == 200:
                    break
            except requests.RequestException:
                pass
            time.sleep(2)
        self.boot_s = time.monotonic() - t0
        print(f"vLLM ready after {self.boot_s:.0f} s on {GPU}")
        cache.commit()  # the first boot compiles for about 80 s; later boots read the result from here
        self.ledger.gpu_warm(SCALEDOWN_S)

    def _post(self, body: dict) -> dict:
        r = self.session.post("http://127.0.0.1:8000/v1/chat/completions", json=body, timeout=240)
        r.raise_for_status()
        return r.json()

    @modal.method()
    def ping(self) -> dict:
        self.ledger.gpu_warm(SCALEDOWN_S)
        return {"boot_s": round(self.boot_s, 1), "gpu": GPU}

    def _read(self, jpeg: bytes) -> dict:
        out = self.core.read_image(self._post, jpeg, self.cfg)
        self.ledger.gpu_warm(SCALEDOWN_S)
        return out

    @modal.method()
    def read(self, jpeg: bytes) -> dict:
        return self._read(jpeg)

    @modal.method()
    def read_volume_file(self, path: str, sha256: str) -> dict:
        """For ``check`` only (no web route reaches it): read one of the test run's image files from the Volume."""
        import hashlib

        if not Path(path).resolve().is_relative_to((Path(MOUNT) / "ecg").resolve()):
            raise ValueError("only files under the Volume's ecg folder")
        jpeg = Path(path).read_bytes()
        if hashlib.sha256(jpeg).hexdigest() != sha256:
            raise ValueError(f"{path} is not the recorded file")
        return self._read(jpeg)

    @modal.exit()
    def stop(self) -> None:
        if hasattr(self, "ledger"):
            self.ledger.gpu_stopped()
        if hasattr(self, "proc"):
            self.proc.terminate()


@app.function(image=web_image, cpu=1, memory=1024, max_containers=2, min_containers=0, scaledown_window=20 * 60)
@modal.concurrent(max_inputs=32)
@modal.asgi_app(label=APP_NAME)
def web():
    from fastapi.staticfiles import StaticFiles

    import ecg_demo_core as core

    reader = Reader()
    api = core.make_api(cfg=core.DemoConfig.from_env(), ledger=core.Ledger(state, _limits()),
                        read_fn=lambda jpeg: reader.read.remote(jpeg), wake_fn=lambda: reader.ping.spawn(),
                        allow_origin_regex=ALLOW_ORIGINS)

    @api.middleware("http")
    async def visitor_address(request, call_next):
        forwarded = request.headers.get("x-forwarded-for")
        if forwarded:  # the first address is the visitor's; make_api's per-address limit reads request.client
            request.scope["client"] = (forwarded.split(",")[0].strip(), 0)
        return await call_next(request)

    api.mount("/", StaticFiles(directory="/root/web", html=True), name="page")
    return api


@app.local_entrypoint()
def check() -> None:
    """One GPU boot. Prints the cold start, then sends the eight stored test ECGs through the live path: every
    answer must equal the one the fold-10 test run recorded for the same image file."""
    import json

    demo = REPO / "inek3/ege/demo"
    recorded = json.loads((demo / "gallery/recorded.json").read_text())["items"]
    stored = {g["id"]: g["response"]["models"] for g in
              json.loads((demo / "contract/stored_outputs.json").read_text())["gallery"]}
    reader = Reader()
    t0 = time.monotonic()
    info = reader.ping.remote()
    print(f"cold start on {info['gpu']}: vLLM ready {info['boot_s']:.0f} s after the container started; "
          f"the first call returned after {time.monotonic() - t0:.0f} s")
    same = total = 0
    for item in recorded:
        path = f"{MOUNT}/" + item["model_input"].split(":", 1)[1]
        t1 = time.monotonic()
        reads = reader.read_volume_file.remote(path, item["sha256"])
        took = time.monotonic() - t1
        for key in ("base", "ecg"):
            equal = reads[key]["content"] == stored[item["id"]][key]["content"]
            same, total = same + equal, total + 1
            print(f"{item['id']:12} {key:4} {'same answer' if equal else 'DIFFERENT'}  {took:5.1f} s")
            if not equal:
                print("   live:  ", reads[key]["content"].replace("\n", " | ")[:300])
                print("   stored:", stored[item["id"]][key]["content"].replace("\n", " | ")[:300])
    print(f"{same} of {total} answers equal the stored ones")
