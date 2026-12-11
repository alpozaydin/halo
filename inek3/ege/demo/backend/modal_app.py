"""Modal deployment of the ECG reader demo: one GPU class running vLLM (base Glimmer + our LoRA) and one CPU web API.

NEVER DEPLOYED. Checked against Modal 1.7.0 source (signatures) and docs read 8 Dec 2026; see research/deep/r2-demo.md.
r3 (agent R, local copy research/deep/r3/rerun/demo-v3; not pushed, not deployed): the same container launch bugs Alp
hit in modal_geneval.py on 2026-12-08 (team-repos/inek3-halo/exp/ecg-pilot/results/2026-12-08-pilot-geneval-probe/
runner-launch-fixes.patch) are fixed here: `python` symlink, --break-system-packages on the image's system pip, and
the local source folders found from any copy (the pushed layout inek3/ege/demo/backend/ resolved r2-serving and the
team repo to folders that do not exist). The image tag stays the release pin (see SERVING_IMAGE).
Deploy only with the team's go-ahead and a workspace budget set (runbook: research/deep/r2-demo/RUNBOOK section in
the report). Commands, from this folder:

    ECG_WITH_HEART_RATE=1 ECG_ADAPTER_ID=<hf-user>/<adapter> ECG_ADAPTER_REVISION=<sha> \
        modal run modal_app.py::prefetch           # CPU only: weights + adapter into the Volume (no GPU billed)
    ... modal deploy modal_app.py                   # publishes https://<workspace>--ecg-reader-api.modal.run
    ... modal run modal_app.py::store_gallery       # one GPU boot: writes ../contract/stored_outputs.json

Pieces
- Reader (GPU, max_containers=1, scale to zero): starts `vllm serve` with glimmer_serving.serve_argv (CONTRACT v1:
  same image, flags, LoRA rank) and the eval's chat template inek3/ecg/muse-glimmer-ecg-route.jinja (inek3/ecg/serve.sh;
  Halo's template ignores the answer_route kwarg), and answers with ecg_demo_core.read_image (the eval's request body).
- api (CPU, asgi): ecg_demo_core.make_api. GET /v1/health reads the shared Dict and never wakes the GPU. POST /v1/wake
  and POST /v1/read spawn Reader.ping when cold and answer 503 "starting" until vLLM is up; the page retries every
  10 s, so no request waits through the boot (web requests are cut at 150 s, docs: guide/webhook-timeouts).
- Cost guard: one GPU container at most; GPU-hours/day, wakes/day and reads/day caps in ecg_demo_core.Limits;
  per-IP rate limit; the workspace budget is the hard backstop (set it in the Modal dashboard).
"""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

import modal

APP_NAME = "ecg-reader"
GPU = os.environ.get("ECG_DEMO_GPU") or "H100"  # 80 GB; see report "GPU choice" (H200 is the no-risk memory option)
SCALEDOWN_S = 10 * 60  # Modal allows 2 s to 60 min (docs: guide/cold-start)
STARTUP_TIMEOUT_S = 20 * 60  # covers @modal.enter (vLLM load); takes precedence over `timeout` (app.py:963, Modal 1.7.0)
CACHE = "/cache"  # one Volume: HF cache (base weights + adapter) and vLLM compile cache
HALO_DIR = "/root/halo"  # serve_argv's halo_dir; unused for the template, which chat_template= replaces
ALLOW_ORIGINS = r"https://([a-z0-9-]+\.)*(hf\.space|huggingface\.co)|http://(127\.0\.0\.1|localhost)(:\d+)?"

# Settings baked into both images at deploy time (read by ecg_demo_core.DemoConfig.from_env in the container).
DEMO_ENV = {k: os.environ.get(k, "") for k in ("ECG_WITH_HEART_RATE", "ECG_WITH_MEASUREMENTS", "ECG_UPLOAD_FIT",
                                               "ECG_ADAPTER_ID",
                                               "ECG_ADAPTER_REVISION", "ECG_GPU_HOURS_PER_DAY", "ECG_DEMO_GPU",
                                               "ECG_GPU_SNAPSHOT")}
# Optional GPU memory snapshot (alpha, docs: guide/memory-snapshot; recipe: examples/vllm_snapshot). It needs vLLM's dev
# routes (/sleep, /wake_up) and --enable-sleep-mode. Safe here only because the Reader exposes no port: the vLLM server
# is reachable from inside its own container alone, and the public API forwards nothing but a fixed ECG request
# (CONTRACT v3 item 14). Off by default; turn on only after a plain cold start has been measured.
SNAPSHOT = DEMO_ENV["ECG_GPU_SNAPSHOT"] == "1"

# The eval's serving template (inek3/ecg/serve.sh): Halo's plus the answer_route kwarg every demo request sends.
ROUTE_TEMPLATE = "inek3/ecg/muse-glimmer-ecg-route.jinja"
CONTAINER_FILES = {  # path in the container -> path relative to (r2-serving | this folder | team repo)
    "/root/glimmer_serving.py": ("serving", "glimmer_serving.py"),
    "/root/ecg_demo_core.py": ("here", "ecg_demo_core.py"),
    "/root/inek3/__init__.py": ("team", "inek3/__init__.py"),
    "/root/inek3/ecg/__init__.py": ("team", "inek3/ecg/__init__.py"),
    "/root/inek3/ecg/labels.py": ("team", "inek3/ecg/labels.py"),
    "/root/inek3/ecg/report.py": ("team", "inek3/ecg/report.py"),
    "/root/inek3/ecg/predict.py": ("team", "inek3/ecg/predict.py"),  # the eval's image part and P(yes) reader
    f"/root/{ROUTE_TEMPLATE}": ("team", ROUTE_TEMPLATE),
}

def find_up(start: Path, rels: tuple[str, ...], must_contain: str) -> Path | None:
    """r3: the first <ancestor>/<rel> holding must_contain, closest ancestor first (same rule as geneval/_paths.py).
    r2 used HERE.parents[1]/r2-serving and HERE.parents[3]/team-repos/halo-private, right only in research/deep/r2-demo;
    in the pushed copy (halo-private inek3/ege/demo/backend) both pointed at folders that do not exist."""
    start = Path(start).resolve()
    for anc in (start, *start.parents):
        for rel in rels:
            if (anc / rel / must_contain).exists():
                return anc / rel
    return None


SERVING_RELS = ("r2-serving", "research/deep/r2-serving", "research/serving-code")  # research / pushed layouts
TEAM_RELS = ("team-repos/halo-private", ".")  # research layout / pushed layout (the backend sits inside halo-private)


def source_roots(here: Path, environ: dict | None = None) -> dict[str, Path | None]:
    env = os.environ if environ is None else environ
    serving = Path(env["GLIMMER_SERVING_DIR"]) if env.get("GLIMMER_SERVING_DIR") else \
        find_up(here, SERVING_RELS, "glimmer_serving.py")
    team = Path(env["INEK3_ROOT"]) if env.get("INEK3_ROOT") else find_up(here, TEAM_RELS, "inek3/ecg/report.py")
    return {"here": here, "serving": serving, "team": team}


if modal.is_local():
    import sys

    HERE = Path(__file__).resolve().parent
    sys.path.insert(0, str(HERE))  # ecg_demo_core for the local entrypoint
    ROOTS = source_roots(HERE)
    if ROOTS["serving"] is None or ROOTS["team"] is None:
        raise SystemExit(f"set GLIMMER_SERVING_DIR / INEK3_ROOT (found {ROOTS['serving']} / {ROOTS['team']})")
    if DEMO_ENV["ECG_WITH_HEART_RATE"] not in ("0", "1"):
        raise SystemExit("set ECG_WITH_HEART_RATE=0 or 1 to match the adapter's training rows (build_dataset.py --heart-rates)")
    if DEMO_ENV["ECG_WITH_MEASUREMENTS"] not in ("", "0", "1"):
        raise SystemExit("ECG_WITH_MEASUREMENTS must be 0 or 1 (default 1: format (b), build_dataset.py --measurement-lines)")
    LOCAL_FILES = [(ROOTS[root] / rel, dst) for dst, (root, rel) in CONTAINER_FILES.items()]
    missing = [str(p) for p, _ in LOCAL_FILES if not p.is_file()]
    if missing:
        raise SystemExit(f"missing files for the image: {missing}")
else:  # inside a container the files are already in place; keep the image definitions identical in shape
    LOCAL_FILES = [(Path(dst), dst) for dst in CONTAINER_FILES]


def _with_files(image: modal.Image) -> modal.Image:
    for src, dst in LOCAL_FILES:
        image = image.add_local_file(src, dst)
    return image


# Release pin, the right tag (human-docs/modal.md:321, CONTRACT item 1). Alp's floating ":vllm-0.32.0" pointed at the
# same manifest on 2026-12-08 (sha256:d52223b873a9e58f281591b1fb1f149d8fd5a75da2ed44ddb6cf18c729f930db) but moves with
# every Halo release (human-docs/installation.md:70-71); do not copy that change here.
SERVING_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"  # = glimmer_serving.SERVING_IMAGE (test checks)
# r3: Alp's launch fixes for this image (runner-launch-fixes.patch): it ships python3 without `python`, and its system
# pip refuses installs without --break-system-packages (PEP 668). The symlink acts only when `python` is missing.
PYTHON_SYMLINK_CMD = 'command -v python >/dev/null 2>&1 || ln -s "$(command -v python3)" /usr/local/bin/python'


def modal_install_cmd(version: str) -> str:
    return f"python3 -m pip install --no-cache-dir --break-system-packages 'modal=={version}'"


serve_image = _with_files(
    modal.Image.from_registry(SERVING_IMAGE)
    .entrypoint([])  # clears the image's `vllm serve` / NGC entrypoint (human-docs/modal.md "Volume and image settings")
    .run_commands(PYTHON_SYMLINK_CMD)
    # Halo's sitecustomize shadows Modal's, so install Modal into the image itself (human-docs/modal.md:327-343).
    .run_commands(modal_install_cmd(modal.__version__))
    .env({**DEMO_ENV, "VLLM_SERVER_DEV_MODE": "1" if SNAPSHOT else "0",  # off unless snapshotting (modal.md:347-352)
          **({"TORCHINDUCTOR_COMPILE_THREADS": "1"} if SNAPSHOT else {}),  # snapshot compatibility (memory-snapshot guide)
          "HF_HOME": f"{CACHE}/hf", "VLLM_CACHE_ROOT": f"{CACHE}/vllm", "HF_XET_HIGH_PERFORMANCE": "1"})
)
api_image = _with_files(
    # requests: ecg_demo_core imports inek3.ecg.predict, which imports it at module level
    modal.Image.debian_slim(python_version="3.11").uv_pip_install("fastapi==0.165.2", "pillow==12.3.0",
                                                                  "requests==2.32.5")
    .env(DEMO_ENV)
)

app = modal.App(APP_NAME)
cache = modal.Volume.from_name("ecg-reader-cache", create_if_missing=True, version=2)
state = modal.Dict.from_name("ecg-reader-state", create_if_missing=True)


def _limits():
    import ecg_demo_core as core

    hours = float(os.environ.get("ECG_GPU_HOURS_PER_DAY") or core.Limits.gpu_hours_per_day)
    return core.Limits(gpu_hours_per_day=hours)


def _adapter_dir() -> str:
    from huggingface_hub import snapshot_download

    return snapshot_download(os.environ["ECG_ADAPTER_ID"], revision=os.environ["ECG_ADAPTER_REVISION"] or None)


@app.function(image=serve_image, volumes={CACHE: cache}, timeout=2 * 3600, cpu=4)
def prefetch() -> None:
    """CPU only: download the pinned base and the adapter into the Volume so the first GPU boot only reads."""
    from huggingface_hub import snapshot_download

    import glimmer_serving as gs

    snapshot_download(gs.MODEL_ID, revision=gs.MODEL_REVISION)
    print("adapter at", _adapter_dir())
    cache.commit()


@app.cls(image=serve_image, gpu=GPU, volumes={CACHE: cache}, max_containers=1, min_containers=0,
         scaledown_window=SCALEDOWN_S, startup_timeout=STARTUP_TIMEOUT_S, timeout=10 * 60,
         enable_memory_snapshot=SNAPSHOT, experimental_options={"enable_gpu_snapshot": True} if SNAPSHOT else None)
@modal.concurrent(max_inputs=8)
class Reader:
    @modal.enter(snap=SNAPSHOT)
    def start(self) -> None:
        """Start vLLM and wait for /health. With SNAPSHOT this runs once, before the snapshot is taken: it also warms
        up and puts vLLM to sleep so the snapshot holds no KV cache (examples/vllm_snapshot)."""
        import requests

        import ecg_demo_core as core
        import glimmer_serving as gs

        self.cfg = core.DemoConfig.from_env()
        self.session = requests.Session()
        self.ledger = core.Ledger(state, _limits())
        self.ledger.gpu_started()  # before loading: boot time and failed boots count against the daily cap
        self.boot_t0 = float(state.get("started_at", 0) or 0)
        argv = gs.serve_argv(HALO_DIR, lora_path=_adapter_dir(),  # CONTRACT v3 item 2; vLLM logs no requests by default
                             chat_template=f"/root/{ROUTE_TEMPLATE}",  # applies answer_route, as serve.sh does
                             extra=["--enable-sleep-mode"] if SNAPSHOT else None)
        self.proc = subprocess.Popen(argv, env={**os.environ})
        self._wait_ready()
        if SNAPSHOT:
            core.read_image(self._post, gs.prepare_image(_blank_page()), self.cfg)  # warm-up: compile + graphs
            self.session.post("http://127.0.0.1:8000/sleep?level=1", timeout=120).raise_for_status()
        else:
            self.ledger.gpu_warm(SCALEDOWN_S)

    @modal.enter(snap=False)
    def restore(self) -> None:
        """After a snapshot restore: wake vLLM. Without SNAPSHOT, start() already ran in this phase.
        A container restored from a snapshot carries boot_t0 from the snapshotting run in memory, but the shared
        started_at was cleared by that run's exit, so the mismatch tells a restore from the snapshotting container."""
        if SNAPSHOT:
            if float(state.get("started_at", 0) or 0) != self.boot_t0:
                self.ledger.gpu_started()
            self.session.post("http://127.0.0.1:8000/wake_up", timeout=300).raise_for_status()
            self._wait_ready()
            self.ledger.gpu_warm(SCALEDOWN_S)

    def _wait_ready(self) -> None:
        import requests

        t0 = time.monotonic()
        while time.monotonic() - t0 < STARTUP_TIMEOUT_S - 60:
            if self.proc.poll() is not None:
                raise RuntimeError(f"vllm serve exited with {self.proc.returncode}")
            try:
                if self.session.get("http://127.0.0.1:8000/health", timeout=2).status_code == 200:
                    print(f"vLLM ready after {time.monotonic() - t0:.0f} s")  # the cold-start number to record
                    return
            except requests.RequestException:
                pass
            time.sleep(2)
        raise RuntimeError("vLLM did not answer /health in time")

    def _post(self, body: dict) -> dict:
        r = self.session.post("http://127.0.0.1:8000/v1/chat/completions", json=body, timeout=240)
        r.raise_for_status()
        return r.json()

    @modal.method()
    def ping(self) -> bool:
        self.ledger.gpu_warm(SCALEDOWN_S)
        return True

    @modal.method()
    def read(self, jpeg: bytes) -> dict:
        import ecg_demo_core as core

        out = core.read_image(self._post, jpeg, self.cfg)
        self.ledger.gpu_warm(SCALEDOWN_S)
        return out

    @modal.exit()
    def stop(self) -> None:
        if hasattr(self, "ledger"):
            self.ledger.gpu_stopped()
        self.proc.terminate()


def _blank_page():
    from PIL import Image

    return Image.new("RGB", (2016, 1568), "white")


@app.function(image=api_image, cpu=1, memory=1024, max_containers=2, min_containers=0, scaledown_window=300)
@modal.concurrent(max_inputs=32)
@modal.asgi_app()
def api():
    import ecg_demo_core as core

    reader = Reader()
    return core.make_api(cfg=core.DemoConfig.from_env(), ledger=core.Ledger(state, _limits()),
                         read_fn=lambda jpeg: reader.read.remote(jpeg), wake_fn=lambda: reader.ping.spawn(),
                         allow_origin_regex=ALLOW_ORIGINS)


@app.local_entrypoint()
def store_gallery(gallery: str = "../gallery/gallery.json", out: str = "../contract/stored_outputs.json",
                  model_dir: str = "") -> None:
    """Run the deployed-identical Reader once over the gallery and save real outputs for the page (no live GPU later).
    Gallery files are already 2016x1568 q92 renders, so their bytes are sent unchanged, as predict.py:57 does.
    The model inputs are not in the repo: ``--model-dir`` names the folder holding gallery/model's files (else
    ecg_demo_core.gallery_inputs looks where rows.jsonl names them). All are found and hash-checked before the GPU starts."""
    import datetime
    import json

    import ecg_demo_core as core

    cfg = core.DemoConfig.from_env()
    g = json.loads(Path(gallery).read_text())
    inputs = core.gallery_inputs(Path(gallery), Path(model_dir) if model_dir else None)  # fails here, before any GPU
    reader = Reader()
    items = []
    for it in g["items"]:
        reads = reader.read.remote(inputs[it["id"]])
        stored = {"generated_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
                  "adapter": f"{cfg.adapter_id}@{cfg.adapter_revision}", "gpu": GPU, "source": "modal Reader"}
        ref = None if it["reference"] is None else {**it["reference"], "ecg_id": it["ecg_id"], "variant": it["kind"]}
        items.append({**{k: it[k] for k in ("id", "title", "kind", "ecg_id", "display", "thumb", "sha256")},
                      "response": core.response(reads, cfg, mock=False, stored=stored, reference=ref)})
    Path(out).write_text(json.dumps({"note": "Real model outputs, stored once.", "gallery": items}, indent=1))
    print(f"wrote {out}: {len(items)} items")
