"""Step-time model for inkling2-small-sft-lora-ep4 and the gain from a faster frozen-bank dequant.
Only one point is measured (1k x 1 = 1.64 s, rows.yaml:389). Everything else is an assumption, stated below."""
import math, itertools

H, I = 4608, 2304
E_RANK = 384 // 4                       # EP4
ELEM_LAYER = E_RANK * (2 * I * H + H * I)   # gate_up [2I,H] + down [H,I]
NV_L, MX_L = 40, 8                      # inkling2.md:38-39
BYTES_NV = 0.5 + 1 / 16 + 2             # nibble + fp8 scale/16 read, bf16 write
BYTES_MX = 1 + 1 / 32 + 2
PASS_GB = ELEM_LAYER * (NV_L * BYTES_NV + MX_L * BYTES_MX) / 1e9
DOWN_FRAC = (H * I) / (2 * I * H + H * I)   # 1/3 of elements

def dequant_s(bw_tbs, passes=3.0, skip_down_pass=False):
    t = passes * PASS_GB / (bw_tbs * 1e3)
    if skip_down_pass:
        t -= DOWN_FRAC * PASS_GB / (bw_tbs * 1e3)   # one of the three down passes removed
    return t

BW_NOW = 1.27   # inkling2.md:179 (0.69 ms) and muse-spark.md:111 (6.50 ms) both give ~1.27 TB/s
T_MEAS = 1.64   # 1k x 1
SEQS = [1024, 2048, 4096, 8192, 16384, 32768]
# Full-attention layer fwd+bwd at 8192 tokens: 41 ms (inkling2.md:181); 8 full layers; x4/3 for the recompute.
def attn_quad_s(seq, batch):
    return batch * 8 * 0.041 * (4 / 3) * max(0.0, (seq / 8192) ** 2 - (seq / 8192))  # only the super-linear excess past 8k

def max_batch(seq, budget_tok):
    return max(0, budget_tok // seq)

def run(c_ms, budget_tok, bw_new, skip_down):
    d_now = dequant_s(BW_NOW)
    other = T_MEAS - d_now - c_ms * 1e-3 * 1024   # fixed non-dequant overhead, calibrated on the one point
    d_new = dequant_s(bw_new, skip_down_pass=skip_down)
    rows = []
    for seq in SEQS:
        for b in dict.fromkeys((1, max_batch(seq, budget_tok))):  # compare.py:333 dedups equal points
            if b == 0 or seq * b > budget_tok:
                rows.append((seq, b, None, None, None)); continue
            var = c_ms * 1e-3 * seq * b + attn_quad_s(seq, b)
            tb = other + var + d_now
            th = other + var + d_new
            rows.append((seq, b, tb, th, tb / th))
    sp = [r[4] for r in rows if r[4]]
    return d_now, other, rows, math.exp(sum(map(math.log, sp)) / len(sp)), len(sp)

if __name__ == "__main__":
    print(f"per-pass traffic per rank: {PASS_GB:.1f} GB; dequant now {dequant_s(BW_NOW):.3f} s/step (3 passes)")
    for bw in (4.0, 5.5, 7.0):
        print(f"  at {bw} TB/s: {dequant_s(bw):.3f} s; with one down pass cached: {dequant_s(bw, skip_down_pass=True):.3f} s")
    print()
    print("c_ms/token budget_tok bw_new skip_down | other_fixed_s | geomean (points)")
    for c, bud, bw, sk in itertools.product((0.15, 0.38), (16384, 24576, 40960), (4.0, 5.5, 7.0), (False, True)):
        d, o, rows, g, n = run(c, bud, bw, sk)
        print(f"{c:5.2f} {bud:6d} {bw:4.1f} {str(sk):5s} | {o:5.2f} | {g:.3f} ({n})")
    print("\nCentral case c=0.38 ms/token, budget 24576 tok/rank, 5.5 TB/s, down cached:")
    d, o, rows, g, n = run(0.38, 24576, 5.5, True)
    for seq, b, tb, th, s in rows:
        print(f"  {seq:6d} x {b:2d}: " + ("does not fit (dropped)" if tb is None else f"base {tb:6.2f} s  head {th:6.2f} s  speedup {s:.3f}"))
    print(f"  geomean {g:.3f} over {n} points")
