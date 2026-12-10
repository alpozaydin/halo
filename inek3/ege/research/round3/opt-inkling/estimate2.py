"""Lever comparison, noise sensitivity and the FAQ's end-to-end conversion. Imports estimate.py's model.
Levers: K = faster kernel only (3 passes at bw_new); R = reuse the recompute's bf16 banks in backward (2 passes at
today's 1.27 TB/s); KR = both (2 passes at bw_new)."""
import math, sys, itertools
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from estimate import PASS_GB, BW_NOW, T_MEAS, SEQS, attn_quad_s, max_batch

def deq(bw, passes): return passes * PASS_GB / (bw * 1e3)

def points(c_ms, bud):
    pts = []
    for seq in SEQS:
        for b in dict.fromkeys((1, max_batch(seq, bud))):  # compare.py:333 dedups equal points
            if b and seq * b <= bud:
                pts.append((seq, b, c_ms * 1e-3 * seq * b + attn_quad_s(seq, b)))
    return pts

def geo(xs): return math.exp(sum(map(math.log, xs)) / len(xs))

def gain(c_ms, bud, d_new, margin=0.0):
    other = T_MEAS - deq(BW_NOW, 3) - c_ms * 1e-3 * 1024
    sp = []
    for seq, b, var in points(c_ms, bud):
        s = (other + var + deq(BW_NOW, 3)) / (other + var + d_new)
        sp.append(1.0 if abs(s - 1) < margin else s)
    return geo(sp)

levers = {"K 5.5": deq(5.5, 3), "K 4.0": deq(4.0, 3), "R": deq(BW_NOW, 2), "KR 5.5": deq(5.5, 2), "KR 4.0": deq(4.0, 2)}
print("dequant s/step:", {k: round(v, 3) for k, v in levers.items()}, "now", round(deq(BW_NOW, 3), 3))
print("\nlever     c=0.15/24k  c=0.38/24k  c=0.38/40k  | c=0.38/24k with max-batch points in noise (margin 8%)")
for name, d in levers.items():
    print(f"{name:8s}  {gain(0.15, 24576, d):.3f}       {gain(0.38, 24576, d):.3f}       {gain(0.38, 40960, d):.3f}       | {gain(0.38, 24576, d, margin=0.08):.3f}")
print("\nEnd-to-end gain 1/(1-p+p/s) (discord-faq.md:45), p unmeasured:")
for s in (1.10, 1.20, 1.30):
    print(f"  s={s:.2f}: " + "  ".join(f"p={p:.1f} -> {1/(1-p+p/s):.3f}" for p in (0.3, 0.5, 0.8, 0.95)))
