"""ECG photo reader: Gradio front end for a Hugging Face Space.

This file runs no model. It calls a backend that serves base Glimmer and Glimmer + our LoRA
(see ../modal_backend/serve_ecg_reader.py) and renders the shared contract in
../contract/schema.md.

Configuration, all through Space variables or secrets (never committed, so the backend can be
moved after the deadline without a push):
  ECG_ENDPOINT   base URL of the backend, e.g. https://<workspace>--ecg-reader-api.modal.run
                 unset -> mock mode: canned answers from mock_responses.json, stamped "Mock data"
  ECG_API_KEY    optional shared secret sent as a header, so only this Space can call the backend
  ECG_TIMEOUT_S  how long to keep retrying while the GPU boots, default 420

Run locally in mock mode:
  pip install "gradio>=5" requests && python app.py
"""
from __future__ import annotations

import base64
import html
import io
import json
import os
import time
from pathlib import Path

import gradio as gr
import requests
from PIL import Image

HERE = Path(__file__).resolve().parent
# In the Space, copy contract/mock_responses.json and gallery/ next to app.py.
ROOT = HERE if (HERE / "mock_responses.json").exists() else HERE.parent
MOCK_PATH = ROOT / "mock_responses.json" if (ROOT / "mock_responses.json").exists() else ROOT / "contract" / "mock_responses.json"
MOCK = json.loads(MOCK_PATH.read_text())

ENDPOINT = os.environ.get("ECG_ENDPOINT", "").rstrip("/")
API_KEY = os.environ.get("ECG_API_KEY", "")
TIMEOUT_S = float(os.environ.get("ECG_TIMEOUT_S", "420"))
MODE = "live" if ENDPOINT else "mock"
RATE_TOLERANCE = 10  # bpm, same as the eval

LABELS = {
    "rhythm": {"SR": "Sinus rhythm", "AFIB": "Atrial fibrillation", "STACH": "Sinus tachycardia", "SBRAD": "Sinus bradycardia"},
    "superclass": {"NORM": "Normal", "MI": "Myocardial infarction", "STTC": "ST/T change",
                   "CD": "Conduction disturbance", "HYP": "Hypertrophy"},
}
QUESTIONS = [("rhythm", "Rhythm"), ("rate_bpm", "Heart rate"), ("superclass", "Diagnostic class"), ("intervals", "Intervals")]

NOTICE = ("**Research demo, not for clinical use.** It does not diagnose and its answers can be wrong. "
          "Never use it to make a decision about a patient.")
PRIVACY = ("Your image goes to a GPU server for this one request and is not stored or logged. "
           "Crop out names, dates of birth and record numbers before you upload.")


# ---------- backend ----------
def backend_status() -> str:
    if MODE == "mock":
        return "Mock data: no model connected"
    try:
        r = requests.get(f"{ENDPOINT}/v1/health", timeout=5, headers=_headers())
        # /v1/health never wakes the GPU; only a read does
        return "Model ready" if r.json().get("status") == "warm" else "Model asleep. It starts when you read an upload (a few minutes the first time)."
    except Exception:
        return "Model offline. Stored example outputs still work."


def _headers() -> dict:
    return {"x-api-key": API_KEY} if API_KEY else {}


def call_backend(img: Image.Image) -> dict:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=90)
    payload = {"image_b64": base64.b64encode(buf.getvalue()).decode(), "models": ["base", "ecg"]}
    t0 = time.time()
    while time.time() - t0 < TIMEOUT_S:  # the backend answers 503 "starting" while the GPU boots
        r = requests.post(f"{ENDPOINT}/v1/read", json=payload, timeout=120, headers=_headers())
        if r.status_code == 503:
            time.sleep(10)
            continue
        if r.status_code == 429:
            raise gr.Error("Too many requests right now. Try again in a minute.")
        r.raise_for_status()
        return r.json()
    raise requests.Timeout()


# ---------- rendering ----------
def _e(x) -> str:
    return html.escape(str(x))


def _verdict(key, answer, ref):
    if not ref or ref.get(key) is None or answer is None:
        return ""
    if key == "rate_bpm":
        d = abs(answer - ref["rate_bpm"])
        return (f'<span class="v hit">Within {RATE_TOLERANCE} bpm</span>' if d <= RATE_TOLERANCE
                else f'<span class="v miss">Off by {d} bpm</span>')
    return '<span class="v hit">Matches reference</span>' if answer == ref[key] else '<span class="v miss">Differs from reference</span>'


def _cell(model: dict, key: str, ref, who: str) -> str:
    if not model.get("readable", True):
        if key == "rhythm":
            why = (model["answers"].get("rhythm") or {}).get("rationale", "")
            return f'<td class="{who}"><div class="cant"><b>Can\'t read this image</b><p>{_e(why)}</p></div></td>'
        return f'<td class="{who}"><span class="muted">Not answered</span></td>'
    a = model["answers"].get(key)
    if key == "intervals":
        if not a:
            return f'<td class="{who}"><span class="muted">{"Not asked" if who == "base" else "Not reported"}</span></td>'
        return (f'<td class="{who}"><span class="ans num">{a["pr_ms"]} / {a["qrs_ms"]} / {a["qt_ms"]} ms</span>'
                f'<span class="long">PR / QRS / QT, axis {a["axis_deg"]}°</span></td>')
    if not a or a.get("answer") is None:
        return f'<td class="{who}"><span class="muted">No parseable answer</span></td>'
    ans = a["answer"]
    if key == "rate_bpm":
        head = f'<span class="ans num">{_e(ans)} bpm</span>'
    else:
        long = LABELS.get(key, {}).get(ans, "")
        head = f'<span class="ans">{_e(ans)}</span>' + (f'<span class="long">{_e(long)}</span>' if long else "")
    probs = ""
    if a.get("option_probs"):
        top = sorted(a["option_probs"].items(), key=lambda kv: -kv[1])[:3]
        probs = '<div class="probs">' + "".join(f"<span>{_e(k)} {round(v * 100)}%</span>" for k, v in top) + \
                '<small>Top 3, from the answer token\'s probabilities</small></div>'
    why = f'<details><summary>Why</summary><p>{_e(a["rationale"])}</p></details>' if a.get("rationale") else ""
    return f'<td class="{who}">{head}{_verdict(key, ans, ref)}{probs}{why}</td>'


def _ref_cell(ref, key) -> str:
    if not ref:
        return '<td class="ref"><span class="muted">None for uploads</span></td>' if key == "rhythm" else '<td class="ref"></td>'
    v = ref.get(key)
    if key == "intervals" or v is None:
        return '<td class="ref"><span class="muted">None</span></td>'
    return f'<td class="ref"><span class="ans">{_e(v)}{" bpm" if key == "rate_bpm" else ""}</span></td>'


def render(resp: dict, note: str = "") -> str:
    base, ecg, ref = resp["models"]["base"], resp["models"]["ecg"], resp.get("reference")
    stamp = '<span class="stamp">Mock data, not model output</span>' if resp.get("mock") else ""
    if resp.get("stored"):
        note = note or f'Stored output, generated {resp["stored"]["generated_at"]} with adapter {resp["stored"]["adapter_revision"]}.'
    rows = "".join(f"<tr><th>{label}</th>{_cell(base, k, ref, 'base')}{_cell(ecg, k, ref, 'ecg')}{_ref_cell(ref, k)}</tr>"
                   for k, label in QUESTIONS)
    lat = lambda m: f'{m["latency_ms"] / 1000:.1f} s' if m.get("latency_ms") is not None else ""
    src = f"Reference: {_e(ref['source'])}" if ref else ""
    return f"""<div class="reading">{stamp}<p class="note">{_e(note)}</p>
<table><thead><tr><th></th><th>Base Glimmer 30B</th><th class="ecg">Glimmer + ECG LoRA</th><th>Reference</th></tr></thead>
<tbody>{rows}</tbody>
<tfoot><tr><th>Time</th><td>{lat(base)}</td><td>{lat(ecg)}</td><td>{src}</td></tr></tfoot></table></div>"""


# ---------- handlers ----------
GALLERY = MOCK["gallery"]


def gallery_path(item) -> str:
    return str(ROOT / item["file"])


def on_example(evt: gr.SelectData):
    item = GALLERY[evt.index]
    return Image.open(gallery_path(item)), item["id"]


def on_upload(_img):
    return ""  # an upload clears the selected example


def on_read(img, example_id):
    if img is None:
        raise gr.Error("Add a photo of an ECG or pick an example first.")
    item = next((g for g in GALLERY if g["id"] == example_id), None)
    if MODE == "mock":
        time.sleep(1.0)
        if item:
            return render(item["response"]), backend_status()
        return render(MOCK["upload_fallback"], "Mock mode shows the same canned answer for any upload."), backend_status()
    if item and item["response"].get("stored"):
        return render(item["response"]), backend_status()  # stored real output, no GPU needed
    try:
        resp = call_backend(img)
    except gr.Error:
        raise
    except requests.Timeout:
        raise gr.Error("The model is still starting. Try again in a minute; examples show stored outputs meanwhile.")
    except Exception:
        raise gr.Error("The model server cannot be reached. Examples still show their stored outputs.")
    return render(resp), backend_status()


CSS = """
/* fixed light colours so the notice and the reading stay legible in Gradio dark mode */
.notice {background:#fbeef0;border:1px solid #eab3bc;padding:.6rem .9rem;border-radius:6px}
.notice, .notice * {color:#1b2130 !important}
.reading {background:#fdfcfc;color:#1b2130;padding:.8rem 1rem;border-radius:6px}
.reading th, .reading td, .reading summary, .reading p {color:#1b2130}
.reading table {width:100%;border-collapse:collapse}
.reading th,.reading td {text-align:left;vertical-align:top;padding:.7rem .8rem .7rem 0;border:0;border-bottom:1px solid #e4e1e3;background:transparent}
.reading thead th {font-size:.85rem;color:#4a5263}
.reading thead th.ecg {color:#1f4fb5}
.reading .ans {display:block;font-size:1.5rem;font-weight:600;line-height:1.15}
.reading .num {font-variant-numeric:tabular-nums}
.reading .ans {color:#1b2130}
.reading .base .ans {color:#5f6675}
.reading .ecg .ans {color:#1f4fb5}
.reading .long {display:block;font-size:.85rem;color:#4a5263}
.reading .v {display:block;font-size:.85rem;margin-top:.2rem}
.reading .v.miss {color:#7b2d5c} .reading .v.hit {color:#4a5263}
.reading .probs {font-size:.8rem;color:#4a5263;margin-top:.3rem;display:flex;gap:.6rem;flex-wrap:wrap}
.reading .probs span, .reading .probs small {color:#4a5263}
.reading .probs small {flex-basis:100%}
.reading .cant {border-left:3px solid #1f4fb5;padding-left:.7rem}
.reading .cant b {color:#1f4fb5;font-size:1.15rem}
.reading .muted {color:#4a5263;font-size:.85rem}
.reading .stamp {display:inline-block;border:2px solid #7b2d5c;color:#7b2d5c;border-radius:4px;padding:.1rem .5rem;font-weight:700;font-size:.85rem}
.reading .note {font-size:.85rem;color:#4a5263}
"""

with gr.Blocks(title="ECG photo reader") as demo:
    gr.Markdown(NOTICE, elem_classes="notice")
    gr.Markdown("# ECG photo reader\nMuse Glimmer 30B, fine-tuned with Halo to read paper ECGs and phone photos of them. "
                "Every answer is shown next to the base model's answer to the same image and the same question.")
    status = gr.Markdown(backend_status())
    example_id = gr.State("")
    with gr.Row():
        with gr.Column(scale=7):
            image = gr.Image(type="pil", label="ECG image", sources=["upload", "webcam", "clipboard"], height=420)
            read_btn = gr.Button("Read this ECG", variant="primary")
            gr.Markdown(PRIVACY)
        with gr.Column(scale=4):
            gallery = gr.Gallery(value=[(gallery_path(g), g["title"]) for g in GALLERY], label="Examples",
                                 columns=2, height=420, allow_preview=False)
            gr.Markdown("Synthetic placeholder sheets. The live demo uses held-out PTB-XL fold-10 renders, "
                        "including ones the model gets wrong.")
    out = gr.HTML("<p>Pick an example or upload a photo, then choose <em>Read this ECG</em>.</p>")

    gallery.select(on_example, None, [image, example_id])
    image.upload(on_upload, image, example_id)
    read_btn.click(on_read, [image, example_id], [out, status])

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=2, max_size=20).launch(css=CSS)
