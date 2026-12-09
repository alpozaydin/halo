"""A2: what M's self-written analysis says and whether its final answer follows it (fold 9, clean + photo).

Draft decisions: see draft_decisions (segment rule, checked by hand on NORM rows after a first, looser regex misread
"NORM: looks normal, no ST changes. Yes." as no); rate = last "<n> bpm" or "rate ~ <n>" in the reasoning.
Usage: python3 -I a2_m_reasoning.py
"""
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import rc_common as C  # noqa: E402

ECHO = "Read this 12-lead ECG. Answer each statement below"
TRAINED = re.compile(r"\A" + r"\n".join(f"{n}: (yes|no)" for n in C.STATEMENTS)
                     + r"\nHeart rate: \d+ bpm\n\\boxed\{[A-Z, ]*\}\Z")


def draft_decisions(text):
    """Per statement, the decision of its LAST decided mention. A mention's segment runs from the name to the end of
    the line or the next statement name, whichever comes first ("SR: yes, AFIB: no" splits; "NORM: looks normal,
    no ST changes. Yes." -> yes, the last yes/no in the segment). Also "So <NAME> yes"."""
    names = "|".join(C.STATEMENTS)
    out = dict.fromkeys(C.STATEMENTS)
    for m in re.finditer(rf"\b({names})\b", text):
        name = m.group(1)
        nxt = re.search(rf"\n|\b({names})\b", text[m.end():])
        seg = text[m.end(): m.end() + (nxt.start() if nxt else len(text))]
        yn = re.findall(r"\b([Yy]es|[Nn]o)\b", seg)
        if yn:
            out[name] = yn[-1].lower() == "yes"
    return out


def draft_rate(text):
    nums = [(m.start(), float(m.group(1))) for m in re.finditer(r"(\d{2,3})\s*bpm", text)]
    nums += [(m.start(), float(m.group(1))) for m in re.finditer(r"rate\s*[~≈]\s*(\d{2,3})", text)]
    return max(nums)[1] if nums else None


def main():
    rec = C.records()
    for variant in ("clean", "photo"):
        M = C.load_preds("M", "image", variant)
        R = {p["ecg_id"]: p for p in C.load_preds("R", "image", variant)}
        B = {p["ecg_id"]: p for p in C.load_preds("base", "image", variant)}
        n = len(M)
        print(f"\n===== M, fold 9 {variant}, n={n}")
        echo = sum(p["reasoning"].startswith(ECHO) for p in M)
        print(f"reasoning opens by echoing the user prompt: {echo}/{n}")
        L = np.array([len(p["reasoning"]) for p in M])
        print(f"reasoning chars median {np.median(L):.0f} p10 {np.percentile(L,10):.0f} p90 {np.percentile(L,90):.0f}")
        print(f"final answer in exact trained format: M {sum(bool(TRAINED.match(p['content'])) for p in M)}/{n}, "
              f"R {sum(bool(TRAINED.match(p['content'])) for p in R.values())}/{n}")
        print(f"reasoning holds a full draft (all 9 statements decided): ", end="")
        drafts = [draft_decisions(p["reasoning"]) for p in M]
        full = sum(all(v is not None for v in d.values()) for d in drafts)
        print(f"{full}/{n}")
        agree = Counter(); known = Counter()
        for p, d in zip(M, drafts):
            for s in C.STATEMENTS:
                if d[s] is not None:
                    known[s] += 1
                    agree[s] += d[s] == bool(p["statements"][s])
        print("final answer == draft decision (where the draft decides): " +
              " ".join(f"{s}={agree[s]}/{known[s]}" for s in C.STATEMENTS))
        # heart rate
        dr = [draft_rate(p["reasoning"]) for p in M]
        both = [(a, p["heart_rate"]) for a, p in zip(dr, M) if a is not None and p["heart_rate"] is not None]
        print(f"rate stated in reasoning: {len(both)}/{n}; final HR == last stated rate: "
              f"{sum(abs(a - b) < 0.5 for a, b in both)}/{len(both)}")
        hrM = np.array([p["heart_rate"] or np.nan for p in M])
        hrR = np.array([R[p["ecg_id"]]["heart_rate"] or np.nan for p in M])
        hrT = np.array([rec[p["ecg_id"]].heart_rate or np.nan for p in M])
        for name, h in (("M", hrM), ("R", hrR)):
            top = Counter(h[~np.isnan(h)].astype(int)).most_common(5)
            print(f"  {name} final HR: share==60 {np.mean(h == 60):.3f}; top values {top}; "
                  f"MAE {np.nanmean(np.abs(h - hrT)):.2f}")
        print(f"  truth HR: share in [58,62] {np.mean((hrT >= 58) & (hrT <= 62)):.3f}, median {np.nanmedian(hrT):.0f}")
        for lo, hi in ((0, 60), (60, 100), (100, 300)):
            sel = (hrT >= lo) & (hrT < hi)
            print(f"  truth HR in [{lo},{hi}) n={sel.sum()}: MAE M {np.nanmean(np.abs(hrM[sel]-hrT[sel])):.2f}, "
                  f"R {np.nanmean(np.abs(hrR[sel]-hrT[sel])):.2f}; mean pred M {np.nanmean(hrM[sel]):.1f} "
                  f"R {np.nanmean(hrR[sel]):.1f} truth {np.nanmean(hrT[sel]):.1f}")
        # STACH calls
        st_yes = np.array([bool(p["statements"]["STACH"]) for p in M])
        st_true = np.array(["STACH" in C.truth(p["ecg_id"]) for p in M])
        fp = st_yes & ~st_true
        print(f"STACH: M yes {st_yes.sum()} (TP {(st_yes & st_true).sum()}, FP {fp.sum()}); "
              f"FP true HR median {np.nanmedian(hrT[fp]):.0f} (share >=90: {np.mean(hrT[fp] >= 90):.2f}); "
              f"FP M-HR median {np.nanmedian(hrM[fp]):.0f}")
        stR = np.array([bool(R[p["ecg_id"]]["statements"]["STACH"]) for p in M])
        print(f"  STACH yes consistent with own HR>100: M {np.mean((hrM[st_yes] > 100)):.2f} of yes; "
              f"R {np.mean(hrR[stR] > 100) if stR.any() else float('nan'):.2f} of yes (R yes={stR.sum()})")
        print(f"  among truth HR>100 (n={(hrT>100).sum()}): M HR>100 {np.mean(hrM[hrT>100]>100):.2f}, R {np.mean(hrR[hrT>100]>100):.2f}")
        # STTC / CD / NORM vocab in reasoning
        def has(p, pat):
            return re.search(pat, p["reasoning"], re.I) is not None
        stt_words = r"ST (depression|elevation)|T[- ]wave inversion|inverted T|T inversion|ST[- ]T change"
        cd_words = r"bundle branch|RBBB|LBBB|wide QRS|QRS (is )?wide|AV block|PR prolong|first[- ]degree|fascicular|hemiblock"
        hyp_words = r"hypertroph|LVH|RVH|voltage|Sokolow"
        for cls, pat in (("STTC", stt_words), ("CD", cd_words), ("HYP", hyp_words)):
            hit = np.array([has(p, pat) for p in M])
            pos = np.array([cls in C.truth(p["ecg_id"]) for p in M])
            yes = np.array([bool(p["statements"][cls]) for p in M])
            print(f"{cls}: reasoning names a {cls} finding in {hit.sum()} rows (truth-pos {pos.sum()}: "
                  f"named in {hit[pos].sum()}); final yes {yes.sum()}; yes when named {yes[hit].sum()}/{hit.sum()}")
        neg = np.array([bool(re.search(r"no ST (elevation|depression|change)|ST normal|normal ST", p["reasoning"], re.I)) for p in M])
        print(f"reasoning asserts normal/no ST change: {neg.sum()} rows; of STTC-positive rows: {neg[np.array(['STTC' in C.truth(p['ecg_id']) for p in M])].sum()}")
        norm_yes = np.array([bool(p["statements"]["NORM"]) for p in M])
        print(f"NORM yes {norm_yes.sum()} (truth NORM {sum('NORM' in C.truth(p['ecg_id']) for p in M)})")
        # base comparison: base also reasons; how often does base reasoning mention rate numbers
        b_rate = [draft_rate((B[p['ecg_id']].get('reasoning') or '')) for p in M]
        print(f"base: reasoning states a rate in {sum(x is not None for x in b_rate)}/{n}")


if __name__ == "__main__":
    main()
