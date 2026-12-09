# r3-opt-inkling (agent O): can the Inkling-2-Small dequant-kernel idea win?

8 Dec 2026, ~21:31 TR (revised after review 13). No GPU was used and nothing was downloaded. The scripts are in `inek3/ege/research/round3/opt-inkling/` and the notes are in `supervision/agent-notes/r3-opt-inkling.md`.

## 10-line answer

1. **Gain.** A bandwidth-bound rewrite of the fused dequant would give a row geomean of about **1.15–1.40**, with a central estimate of **~1.22** `[hypothesis]`. It is ~1.8× at 1k×1, but only ~1.07× at every max-batch point, because the cost is fixed per step. Only 1k×1 has ever been measured.
2. **Free extra lever.** Reusing the recompute's bf16 banks in backward cuts 3 passes to 2 and is bit-identical. Alone it gives ~1.08; with the kernel, ~1.25. It costs about +1.9 GiB of peak memory `[hypothesis]`, which can make a max-batch point run out of memory.
3. **Compute is the blocker.** The only scored row that uses the kernel needs a single node with 4 GPUs (B300/B200/H200). We hold no path to one that is proven to work.
   - Modal: our credit code is dead, and multi-GPU `compare.py` fails under gVisor in a kit file we may not patch.
   - HF Jobs: offers `h200x4` at $20/h against our HF credit (listed as $150 but unverified; the same plan line's Modal figure is stale). The row has never run on an H200.
   - A full 3-repeat measurement is ~110 launches, about 6–8 h, so ~$120–$250.
4. **A 1-GPU microbenchmark reserves nothing.** It can timestamp the idea (first push of implemented and tested code), but uniqueness is paid only if the final submission shows a gain on the 4-GPU row.
5. **Uniqueness risk is high.** Halo's own docs say the dequant is "about 9 s of a 19 s step" (`muse-spark.md:111`). Any of the 81 opt-inkling teams (count from the brief) can see that, and strong teams commit privately without saying anything. There is no public sign of rivals, but by construction there could not be.
6. **Design.** A 1-D flattened, power-of-two tile (8–16k elements per program, 16-B vector loads, `num_warps` 8, row-tail mask, no autotune). The arithmetic per element is unchanged, so the output stays bit-identical. About 60–90 changed lines in `dequant_triton.py`, plus ~20 for the reuse lever.
7. **Recommendation: NO-GO this week.** ECG's general-check collapse needs every person, and the compute path is unproven.
8. It becomes a conditional go only if all three of these hold:
   - someone off the ECG critical path owns it;
   - the HF credit balance is confirmed, and a ~$10 `h200x4` smoke run proves the row runs there;
   - Ege approves ~$150–250 by about 10 Dec.
9. **Confidence.** Medium on the cost arithmetic (it matches two Halo measurements at 1.27 TB/s). Low on the per-point step times (one measured point). Low on the compute path.

## Evidence

### What the kernel does today (measured by Halo, read by me)
- **Tiling.** `dequant_triton.py:82` launches one program per bank row per 256 columns. Each program loads 128 B of nibbles and 16 B of scales and stores 512 B (`:41-46`). A 16-expert 4608×4608 bank is ~1.33M tiny programs.
- **Speed.** The doc's 0.69 ms per 16-expert NVFP4 bank (`inkling2.md:179`) works out to 1.26 TB/s. Muse Spark's 6.50 ms per 64-expert layer (`muse-spark.md:111`) gives the same ~1.27 TB/s. So the ceiling is the kernel, not the shape. A B300's HBM is ~8 TB/s `[hypothesis: vendor spec, not checked here]`.
- **Three passes per step.**
  - `frozen_banks.py:82` sends every expert GEMM through `frozen_bank_grouped_mm`.
  - The forward dequantizes the whole bank (`frozen_bank.py:169`), and the backward dequantizes it again (`:174`). Nothing is cached.
  - The row runs reentrant checkpointing (`configs/inkling2-small-sft-lora-ep4.yaml:23-25`), so the forward runs twice: forward, recompute, backward. Halo's own count agrees (`muse-spark.md:111`).
- **Traffic.** Per rank at EP4: 96 experts × (4608·4608 + 4608·2304) × 48 layers = 146.8G elements. That is 40 NVFP4 layers at 2.5625 B per element and 8 MXFP8 layers at 3.03 B per element (`inkling2.md:38-39`), or **387.6 GB per pass**.
  - At 1.27 TB/s that is **0.915 s per step**, out of the measured 1.64 s at 1k×1 (`rows.yaml:389`).
  - Script: `opt-inkling/estimate.py`.

### Obstacle 1: dilution and the expected gain (estimated)
The model is step = fixed overhead + dequant + c·tokens + the quadratic excess of full attention past 8k. The attention term is 41 ms per full layer at 8k (`inkling2.md:181`), × 8 layers × 4/3 for the recompute. The model is calibrated on the single measured point.

**Assumptions:**
- **`c` (per-token cost)** `[hypothesis]`:
  - 0.38 ms/token: the WebInstruct run's training took up to 22 s for ≤4 packed micro-batches of ≤8,192 tokens at EP2, with 4 dequant passes of 0.61 s each per micro-batch (`inkling2.md:189,203`). That gives ≥0.37 ms/token outside the dequant.
  - 0.15 ms/token: a FLOPs bound (~100 GFLOP/token at 30% of ~2.25 PF/s).
- **Token budget per rank** (sets `batch: max`) `[hypothesis]`:
  - The base leaves ~156 GiB free at 1k×1 (268 − 111.8 GiB).
  - Each 1k tokens costs ~1.8 GiB held (`inkling2.md:129`), plus the attention-residual and logit transients (`:130-132`).
  - That gives 16k–40k tokens. At 24k, 32k does not fit for the base and drops out with no penalty (`discord-faq.md:56`).
- **New bandwidth:** 4.0–7.0 TB/s `[hypothesis]`. Nothing local measures what is achievable on a B300.

**These numbers are for B300 only.** On the one candidate path, `h200x4`, two things change:
- Headroom is ~19 GiB (131 GiB − 111.8, if the 1k×1 figure carries over), so max batches are tiny and the points from ~8k up probably drop out.
- H200's HBM is ~4.8 TB/s `[vendor spec, unchecked]`, and today's kernel speed there is unmeasured, so neither the 0.915 s baseline nor the target transfers.

The gain on H200 is therefore unknown. With fewer diluted long points it could even be higher. The jury may rerun on other GPU types and normalize (`discord-faq.md:54`).

Central case (c = 0.38, 24k budget, 5.5 TB/s, **down bank cached**: `estimate.py` `run(0.38, 24576, 5.5, True)`, dequant 0.188 s per step, geomean 1.233 over 9 points), from `estimate.out`. Without the down cache (kernel only), the same case gives 0.211 s and 1k×1 at 0.94 s / 1.75×, as in the lever table below:

| Point | Base s | Head s | Speedup |
|---|---|---|---|
| 1k×1 / 1k×24 | 1.64 / 10.6 | 0.91 / 9.9 | 1.80 / 1.07 |
| 2k×1 / 2k×12 | 2.03 / 10.6 | 1.30 / 9.9 | 1.56 / 1.07 |
| 4k×1 / 4k×6 | 2.81 / 10.6 | 2.08 / 9.9 | 1.35 / 1.07 |
| 8k×1 / 8k×3 | 4.36 / 10.6 | 3.64 / 9.9 | 1.20 / 1.07 |
| 16k×1 (= max; one point, as `compare.py:333` deduplicates equal points) | 8.35 | 7.62 | 1.10 |
| 32k | does not fit | | dropped |

Geomeans by lever, from `estimate2.out`:

| Lever | Dequant s/step | c=0.15, 24k | c=0.38, 24k | c=0.38, 40k | c=0.38, 24k, max-batch points in an 8% noise margin |
|---|---|---|---|---|---|
| Kernel at 5.5 TB/s | 0.211 | 1.32 | 1.22 | 1.18 | 1.19 |
| Kernel at 4.0 TB/s | 0.291 | 1.27 | 1.19 | 1.15 | 1.16 |
| Reuse only (2 passes, today's kernel) | 0.610 | 1.12 | 1.08 | 1.07 | 1.06 |
| Kernel at 5.5 + reuse | 0.141 | 1.37 | 1.25 | 1.20 | 1.21 |

- **Noise.** A point inside its noise margin counts as 1.0. The margin is the larger of 1% and 4× the repeat scatter (`reference-benchmarks.md:291`). The max-batch points sit near +7%, so they are at risk.
- **End-to-end conversion.** `discord-faq.md:45` gives 1/(1−p+p/s). `p` is measured by the jury and is unknown to us. At s = 1.2: p = 0.5 → 1.09, p = 0.8 → 1.15, p = 0.95 → 1.19. The kit runs 25 steps after a ~330 GB model load, but `p` refers to a full reference training run, so it is probably high.
- **Can the other passes be cheaper?**
  - **Reuse lever (bit-identical).** Keep the bf16 bank that the recompute forward already built in `ctx` until the backward. It is the same function of the same bytes.
  - It must cache only during the recompute, for example only when `torch._C._current_graph_task_id() >= 0`, which means "inside a backward" `[hypothesis: not tested]`. Without that guard, a run with checkpointing off would pin 48 layers × ~5.7 GiB.
  - Cost: gate/up (3.8 GiB) and down (1.9 GiB) are both held through the down backward, about +1.9 GiB peak over the base `[hypothesis]`. Caching only the down bank adds ~0 peak but saves only ~1%.
  - The first pass cannot be skipped: the no-grad forward needs the weights.
  - A fused dequant-in-GEMM would remove the bf16 round trip entirely. But it is not bit-identical to `F.grouped_mm` (the accumulation order differs), it is ~300+ lines, and it is out of scope for 5 days.
- **Rule that bites the reuse lever.** The `batch: max` size is probed on the base tree (`reference-benchmarks.md:144-145`). A head that runs out of memory where the base fits fails the whole result (`discord-faq.md:56`).

### Obstacle 2: compute (checked; partly could not check)
- **No 1-GPU scored path.** `inkling2-mini-sft-lora-1gpu` dequantizes the experts to bf16 at load (`rows.yaml:369`), so only the 4-GPU Small row exercises this kernel. A 1-GPU microbenchmark (`tests/gpu/kernels/test_frozen_bank_fused_dequant.py` already times it) proves bit-identity and bandwidth, but it is not a scored result.
- **Modal.**
  - Offers B200 at ~$7.49/h and B300 at ~$8.99/h per GPU (https://modal.com/pricing). Halo's docs show B200, H200 and H100 (`human-docs/modal.md:31-35`).
  - The team's Modal credits are needed for ft-meta; no separate budget exists for this.
  - Multi-GPU `compare.py` dies under gVisor. `free_port()` reads `/proc/sys/net/ipv4/ip_local_port_range` (`tests/common/ports.py:19`, called from `launching.py:199`). The report is in `discord-updates.md` and is still unanswered as of the 19:03 delta.
  - `ports.py` is a kit helper (`provenance.py:42`). Every kit file must be the base's copy (`reference-benchmarks.md:236-242`), so we cannot patch it in the head.
- **HF Jobs.**
  - `h200x4` costs $20/h (4×141 GB, 12 TB disk). There are no B200 or B300 flavors (https://huggingface.co/docs/huggingface_hub/guides/jobs). Our HF credit is $150 (`TRACK-ECG-PLAN.md:392`).
  - H200 is a ranked GPU type (`optimization.md:24`).
  - Could not check: whether the row fits and runs on H200 (it is only measured on B300, 111.8 GiB at 1k×1), whether `/proc/sys` is readable there, and whether the model repo can be mounted as a volume to skip the ~330 GB download.
- **Others.** Nebius credit is Token Factory only, with no GPUs (`r2-rules.md:233`). The team holds no Baseten, Brev or Lambda credits (`TRACK-ECG-PLAN.md:392`). I did not research paid offers, under the no-money rule.
- **Size of a measurement.**
  - At most 12 points × 3 repeats × 2 sides = 72 measured launches (fewer when a max batch resolves to 1, since `compare.py:333` deduplicates equal points, or when the base cannot fit 32k), plus up to ~36 max-batch probes and 2 warm-ups. Each launch is a model load plus 25 steps.
  - At ~3–5 min per launch that is ~6–8 h. On `h200x4` that is ~$120–160; on 4×B300 at Modal prices, ~$215–290 `[estimate]`.
  - The minimum is 3 repeats (`optimization.md:27`, README:201; this row is not on the 2-repeat list). `discord-faq.md:57` says one repeat per side is enough, but that answer is about the jury's rerun time.
- **30-minute rule: open question.** `optimization.md:25` limits a submission to 30 minutes "from the start of the job to measuring the optimization's e2e effect". `discord-faq.md:58` says that one repeat should fit and that launch time may be left out. At 3–5 min per launch, though, even one repeat per side of 12 points (24 launches) exceeds 30 minutes. README:188 calls four launches "the fewest a rerun makes". So it is unclear how much of the sweep the jury reruns.

### Obstacle 3: uniqueness (checked)
- **Rule.** An idea counts from "the first push to your private repo of code that is implemented and tested". "Only a method that is in your final submission and shows a gain earns uniqueness" (`discord-faq.md:64`). Branches are logged every 30 minutes (`optimization.md:68`).
- This confirms supervisor S3. A push tested on 1 GPU sets the timestamp, but it reserves nothing unless a 4-GPU row result follows. A heavy repeat of an earlier team's method scores 0 (`how-to-submit.md:86`).
- **Public evidence.**
  - `whitecircle/halo` has 1,246 public forks. `gh search code _nvfp4_bank_kernel` finds only upstream, an unmodified fork and our private repo.
  - Upstream `main` and `competition` last touched the kernel on 2 and 4 Dec (Muse Spark), so it has not been sped up.
  - The 19:03 Discord delta shows no public talk of dequant or frozen-bank kernels. apsys said commit counts are "pretty skewed by top teams".
  - Competitors' repos are private, so the absence of evidence means little.
- **Why the risk is high.** The bottleneck is advertised in Halo's docs (`muse-spark.md:111`, `inkling2.md:179`), it is the obvious first profile hit, and 81 teams are in the track.
- **How early to push.** The same day the bit-identity test passes on any GPU, and in any case before the 4-GPU measurement.
- **Modularity.** The same kernel serves the Muse Spark NVFP4 EP4 recipe (README:49). The scored opt-meta row uses bf16 experts (`rows.yaml:633-673`), so that is a modularity mention, not a second gain.

### Obstacle 4: design (no GPU run)
- **Tile.** Today's tile is pinned to 256 because 2304 = 2⁸·9 and `tl.arange` needs a power of two. Instead, treat each bank as one flat stream of E·N·K elements: the data and scales are contiguous and K-block-aligned, and nothing crosses a block.
  - Element `i` maps to packed byte `i//2`, scale `i//16` (or `i//32` for MXFP8), and row `i//K`.
  - A block of 8–16k elements spans several rows, so it can cross an expert boundary or a Muse Spark `[E, G]` row-group boundary. All 3 rows of the 3×256 test bank fit in one block. So the NVFP4 kernel cannot keep today's one scalar global-scale load per program (`dequant_triton.py:44`). It must gather the global scale per scale block, as a vector of `BLOCK/16` entries indexed by `(s // (K // 16)) // rows_per_scale` for scale index `s`. That is exact because 16 divides K, so a scale block never straddles a row. The gather is a cached load of a tiny `[E·G]` array and costs no bandwidth.
  - Use a power-of-two `BLOCK` of 8,192–16,384 elements, 4–8 KB read per program, and `num_warps` 8. That gives ~20–40k programs per 16-expert bank instead of 1.33M.
  - Loads are contiguous 16-B vectors. Mask the tail.
  - Optional: a persistent grid of a few programs per SM looping over blocks, and `eviction_policy="evict_first"` on the stores.
  - NVFP4 and MXFP8 keep their own kernels. The MXFP8 kernel has no global scale and keeps its NaN code 255.
- **Why it stays bit-identical.** Every output element is still `bf16(mul_rn(e2m1(code), mul_rn(fp8_scale, global)))`, or `bf16(mul_rn(e4m3, pow2(e)))` for MXFP8. These are the same ops in the same order, with no reduction. Only the mapping from programs to elements changes.
- **Traps the existing GPU test enforces** (`test_frozen_bank_fused_dequant.py`):
  - **Bit equality:** checked as int16 views (`:79`) on every e2m1 code, the NaN and smallest e8m0 scales, and subnormal fp8 scales.
  - **Compile count:** no new binary may compile after warm-up (`:150-170`; `:161` asserts one binary per format and K, 7 in all). The constexprs are `K` and `BLOCK`, and `BLOCK` must be one fixed value per format, never per call. Add the new element-count argument to `do_not_specialize`, next to the existing `rows_per_scale`, and keep `do_not_specialize_on_alignment` on `global_ptr` and `scales_ptr` (`dequant_triton.py:32,50`). Do no autotuning: it would also show up in the kit's `cold_launches` check.
  - **Odd rows:** the 3×256 odd-row bank (`:25`) needs the tail mask.
  - **Alignment:** one-expert slices with scales and global off 16-B alignment (`dequant_triton.py:30-32,49`).
  - **Group scales:** `[E, G]` group scales (Spark's two halves).
  - The CPU tests are `tests/cpu/kernels/test_frozen_bank.py` (343 lines). Add a GPU bandwidth assertion next to `check_speed`.
- **Line count** `[estimate]`. About 70–100 changed lines in `dequant_triton.py`, which is the same file with a new indexing scheme. The per-block global-scale gather adds ~5–10 lines to the earlier 60–90. Add ~20 lines in `frozen_bank.py` for the guarded reuse. Tests do not count (`discord-faq.md:51`).

## Ranked fixes, if the team ever goes ahead

| # | Fix | Gain (geomean) | Cost | Risk | How to verify |
|---|---|---|---|---|---|
| 1 | Flat-tile kernel, bit-identical | ~1.15–1.32 | 1 person-day, plus a 1-GPU test run (~$5) | Max-batch points within noise; another team gets there first | `test_frozen_bank_fused_dequant.py` passes and logs ≥4 TB/s; then `compare.py run inkling2-small-sft-lora-ep4 --base <sha>` at 3 repeats |
| 2 | Reuse recompute banks in backward, guarded | +~0.03 on top of #1 (~1.08 alone) | 0.5 day | Out of memory at `batch: max` fails the whole result | Peak memory per point from the kit; must not exceed the base's at the probed batch |
| 3 | First prove the 4-GPU path: one preview launch per side on `h200x4` | 0 (feasibility) | ~$10–35 HF credit | Row may not fit or run on H200 | `relaxed_repeats.py preview run inkling2-small-sft-lora-ep4 --base <sha>` exits with a raw gain line |

## Open questions
- Does the row run on 4×H200 (memory at 1k×1, DeepEP on Hopper), and does HF Jobs allow reading `/proc/sys`?
- Will the organizers fix or allow a workaround for the Modal gVisor `free_port()` failure?
- What bandwidth does a flat-tile Triton kernel actually reach on a B300 or H200? This needs one 1-GPU run.
- What are the real step times and max batches at 2k–32k? Only 1k×1 is measured.
- What `p` will the jury measure for Inkling-2-Small's step-time share?
