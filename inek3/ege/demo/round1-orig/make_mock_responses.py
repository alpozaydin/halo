"""Write contract/mock_responses.json: MOCK outputs for the placeholder gallery.

Every value here is invented to exercise the UI. Nothing in this file is a model
output or a measurement. `mock: true` is set on every response and the UI stamps it.
The base-model answers imitate the failure pattern we measured on base Glimmer
(rarely says NORM, invents conduction disease, misses tachycardia), but they are
not real outputs. In production this file is replaced by stored real outputs of the
final adapter on fold-10 renders (`mock: false`, `stored: {...}`).
"""
import json
from pathlib import Path

BASE_ID = "meta-models/Muse-Glimmer-30B"
OURS_ID = "inek3/glimmer-ecg-lora (placeholder id)"


def a(answer, rationale, probs=None):
    raw = f"{rationale} Answer: {answer}" if answer is not None else rationale
    return {"answer": answer, "rationale": rationale, "raw": raw, "option_probs": probs}


def model(mid, ms, rhythm, rate, sup, intervals=None):
    return {"model_id": mid, "latency_ms": ms, "readable": True,
            "answers": {"rhythm": rhythm, "rate_bpm": rate, "superclass": sup, "intervals": intervals}}


def unreadable(mid, ms, why):
    u = a("UNREADABLE", why)
    return {"model_id": mid, "latency_ms": ms, "readable": False,
            "answers": {"rhythm": u, "rate_bpm": u, "superclass": u, "intervals": None}}


def ref(rhythm, rate):
    return {"rhythm": rhythm, "rate_bpm": rate, "superclass": None,
            "source": "generator parameters (synthetic placeholder)", "ecg_id": None}


ITEMS = [
    {"id": "sinus-72-clean", "file": "gallery/sinus-72-clean.png", "title": "Clean print, regular rhythm", "style": "clean",
     "reference": ref("SR", 72),
     "base": model(BASE_ID, 3410,
                   a("AFIB", "The baseline shows irregular activity in several leads, suggesting atrial fibrillation."),
                   a(88, "Counting complexes in the rhythm strip gives roughly 88 beats per minute."),
                   a("CD", "QRS complexes appear widened in V1, which suggests a conduction disturbance.")),
     "ecg": model(OURS_ID, 3620,
                  a("SR", "RR intervals are regular at about 0.83 s. A P wave precedes every QRS.",
                    {"SR": 0.93, "AFIB": 0.03, "STACH": 0.01, "SBRAD": 0.03}),
                  a(72, "Twelve QRS complexes in 10 s on lead II; RR about 0.83 s."),
                  a("NORM", "Narrow QRS, no ST deviation, upright T waves in the lateral leads.",
                    {"NORM": 0.81, "MI": 0.05, "STTC": 0.08, "CD": 0.04, "HYP": 0.02}),
                  {"pr_ms": 160, "qrs_ms": 88, "qt_ms": 390, "axis_deg": 50})},
    {"id": "sinus-tachy-118-clean", "file": "gallery/sinus-tachy-118-clean.png", "title": "Clean print, fast rhythm", "style": "clean",
     "reference": ref("STACH", 118),
     "base": model(BASE_ID, 3280,
                   a("SR", "P waves are present before each QRS complex, consistent with sinus rhythm."),
                   a(96, "The rate appears to be around 96 beats per minute."),
                   a("HYP", "Tall R waves in the lateral leads may indicate ventricular hypertrophy.")),
     "ecg": model(OURS_ID, 3550,
                  a("STACH", "Regular RR at about 0.51 s with a P wave before each QRS; rate above 100.",
                    {"SR": 0.12, "AFIB": 0.02, "STACH": 0.85, "SBRAD": 0.01}),
                  a(116, "About 19 to 20 QRS complexes in 10 s on lead II; RR about 0.51 s."),
                  a("NORM", "No ST deviation or Q waves; QRS narrow.",
                    {"NORM": 0.62, "MI": 0.06, "STTC": 0.22, "CD": 0.06, "HYP": 0.04}))},
    {"id": "afib-96-clean", "file": "gallery/afib-96-clean.png", "title": "Clean print, irregular rhythm", "style": "clean",
     "reference": ref("AFIB", 96),
     "base": model(BASE_ID, 3190,
                   a("SR", "The rhythm looks regular with consistent P waves."),
                   a(75, "Approximately 75 beats per minute."),
                   a("MI", "Q waves in the inferior leads raise concern for prior myocardial infarction.")),
     "ecg": model(OURS_ID, 3480,
                  a("AFIB", "RR intervals vary from about 0.4 s to 0.9 s with no regular pattern; no distinct P waves.",
                    {"SR": 0.05, "AFIB": 0.89, "STACH": 0.04, "SBRAD": 0.02}),
                  a(102, "About 17 QRS complexes in 10 s on lead II; irregular, so the rate is an average."),
                  a("NORM", "No ST deviation; QRS narrow.",
                    {"NORM": 0.44, "MI": 0.07, "STTC": 0.31, "CD": 0.12, "HYP": 0.06}))},
    {"id": "sinus-brady-48-photo", "file": "gallery/sinus-brady-48-photo.jpg", "title": "Phone photo, slow rhythm", "style": "photo",
     "reference": ref("SBRAD", 48),
     "base": model(BASE_ID, 3660,
                   a("AFIB", "Irregular baseline in the photograph suggests fibrillatory waves."),
                   a(70, "The heart rate is approximately 70 bpm."),
                   a("CD", "Prolonged intervals suggest a conduction delay.")),
     "ecg": model(OURS_ID, 3910,
                  a("SBRAD", "Regular RR at about 1.25 s with P waves before each QRS; rate below 60.",
                    {"SR": 0.21, "AFIB": 0.03, "STACH": 0.01, "SBRAD": 0.75}),
                  a(49, "Eight QRS complexes in 10 s on lead II; RR about 1.25 s."),
                  a("NORM", "No ST deviation or pathological Q waves visible.",
                    {"NORM": 0.58, "MI": 0.08, "STTC": 0.18, "CD": 0.11, "HYP": 0.05}))},
    # deliberately a miss: the gallery must show where our model is wrong too
    {"id": "afib-110-photo", "file": "gallery/afib-110-photo.jpg", "title": "Phone photo, irregular rhythm", "style": "photo",
     "reference": ref("AFIB", 110),
     "base": model(BASE_ID, 3540,
                   a("STACH", "The rhythm is fast and appears sinus."),
                   a(110, "Rate approximately 110 beats per minute."),
                   a("STTC", "Nonspecific ST-T changes in the precordial leads.")),
     "ecg": model(OURS_ID, 3870,
                  a("STACH", "RR intervals look mostly regular at about 0.55 s; P waves hard to see in the photo.",
                    {"SR": 0.10, "AFIB": 0.38, "STACH": 0.50, "SBRAD": 0.02}),
                  a(108, "About 18 QRS complexes in 10 s on lead II."),
                  a("NORM", "No clear ST deviation.",
                    {"NORM": 0.49, "MI": 0.08, "STTC": 0.27, "CD": 0.10, "HYP": 0.06}))},
    {"id": "sinus-80-glare", "file": "gallery/sinus-80-glare.jpg", "title": "Phone photo with glare, cropped", "style": "unreadable",
     "reference": ref("SR", 80),
     "base": model(BASE_ID, 3300,
                   a("AFIB", "The tracing shows an irregularly irregular rhythm."),
                   a(124, "The rate is about 124 bpm."),
                   a("MI", "ST elevation is visible in several leads.")),
     "ecg": unreadable(OURS_ID, 2980,
                       "Glare covers the middle of the sheet and the left leads are cut off; the rhythm strip is not visible. "
                       "Retake the photo flat, in even light, with the whole sheet in frame.")},
]


def main():
    gallery = [{"id": it["id"], "file": it["file"], "title": it["title"], "style": it["style"],
                "response": {"schema": "ecg-read/v0", "mock": True, "stored": None,
                             "models": {"base": it["base"], "ecg": it["ecg"]}, "reference": it["reference"]}}
               for it in ITEMS]
    upload = {"schema": "ecg-read/v0", "mock": True, "stored": None, "reference": None,
              "models": {"base": ITEMS[0]["base"], "ecg": ITEMS[0]["ecg"]}}
    doc = {"note": "MOCK DATA. Invented to exercise the UI; not model outputs, not measurements.",
           "gallery": gallery, "upload_fallback": upload}
    path = Path(__file__).resolve().parent.parent / "contract" / "mock_responses.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(doc, indent=2, ensure_ascii=False))
    print("wrote", path)


if __name__ == "__main__":
    main()
