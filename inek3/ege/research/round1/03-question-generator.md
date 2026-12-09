# 03 · Fresh-item question generator and ECG domain knowledge

Ege's deliverable. Written 8 Dec 2026 for team inek[3], track `ft-meta` (Muse Glimmer 30B, ECG photo reader).

Prototype: `research/03-question-generator/`. It runs on the standard library plus Pillow, and its 37 unit tests pass (measured).

**Labels:**
- **[V]** = checked against a source I opened.
- **[relayed]** = a quote another agent read for me.
- **[not opened]** = cited but not read.
- **[inf]** = my inference.
- **measured** = I ran it.
- **estimate** = I did not run it.

---

## Decisions / recommendations

1. **Ship the generator as its own command, and keep `eval_command` eval-only.**
   - The organizers say the eval command is "ONLY an eval command with no training and no other stuff" (Discord, apsys, 7 Dec 21:25) [V].
   - The manifest has no generator field. Unknown keys outside `extra` make the file unreadable (`competition/submission.yaml:13-14`) [V]. AGENTS.md allows "names of your own only inside `extra`", and each such value must be a quoted string [V].
   - So:
     - put `fresh_items_command: "bash <path>/fresh.sh <seed> <n>"` under `extra`;
     - repeat the command in `notes` and in SUBMISSION.md;
     - let `eval_command` take `--items <path>` so the same scorer runs on our frozen set and on fresh items.
2. **Fresh items reuse fold-10 records, with new renders, new wording and a new draw. Do not try to reserve unseen records.**
   - Agent 01's frozen test manifests (`research/01-data/out/manifest_test.csv`) already touch 2,045 of the 2,155 clean fold-10 records. Excluding them leaves 110 records and **zero** strict-single-superclass items (measured).
   - Strict HYP has only 26 clean test records, so a split was never feasible.
   - Freshness therefore means:
     - records drawn again by the jury's seed;
     - a new ecg-image-kit render (new layout, noise, rotation, creases);
     - eval-pool wording and option order.
   - Being of "the same kind" is what the jury asks for [V].
   - The scorer takes `--frozen-ids manifest_test.csv` and reports a seen-record vs unseen-record slice, so any memorisation of specific records stays visible. In a 500-item seed-123 draw, 464 of 475 real items reuse a frozen-test record (measured).
   - `--exclude-ids` stays available for the jury.
   - **Nobody trains on fold 9 or 10.** Fold 9 is for the gate and threshold tuning only.
3. **Two disjoint template pools.**
   - Training rows use `--pool train`. The frozen eval and the jury's fresh items use `--pool eval`.
   - The jury checks "exact and near-duplicate overlap between your training data and both your eval and the fresh items" [V]. Sharing stems would make every fresh prompt look like a near-duplicate of a training row.
   - The generator counts exact and 8-gram overlaps against a training JSONL (`--train-jsonl`, `--fail-on-overlap`).
   - **Alp's data builder must import `ecgqa.templates` with `pool="train"`, or copy that pool.**
4. **The generator follows agent 01's label rules (`research/01-data.md`).** They produce the same fold-10 test counts:
   - strict single superclass: CD 181, MI 180, HYP 26 after noise exclusion;
   - rhythm: AFIB 145, STACH 76, SBRAD 58.

   The rules:
   - **Strict single superclass:** all diagnostic codes in one class, at least one with likelihood ≥ 50.
   - **NORM:** only with SR.
   - **Multi-label:** a class is present when a code has likelihood ≥ 50 or 0. A class whose only codes are 1–49 is *masked* and scored neither way.
   - **HR:** mean of GE 12SL and Uni-G ventricular rate. Dropped if they differ by more than 5 bpm, or if the record is paced.
   - **Rhythm:** checked against *both* algorithms. SR only at 60–100 bpm, SBRAD only under 60, STACH only over 100.
   - **Intervals:** consensus values within 20 ms. QTc is Bazett, never the vendor "QTc used" column.
   - **Noise:** `electrodes_problems` and `burst_noise` records are out of every pool (43 in fold 10).

   My own checks point the same way (12SL only, folds 9+10, measured):
   - **Rhythm:** 503 of 3,333 SR records have a 12SL HR under 60. PTB-XL's SBRAD follows the traditional <60 cut-off (median 49; 122 of 126 under 60), not the 2018 guideline's <50.
   - **Axis:** PTB-XL's `heart_axis=LAD` is a 12SL-normal axis in 615 of 762 records, so it means "leftward", not "left axis deviation". The label is therefore the 12SL axis bin with a 10° dead band, and Uni-G must agree on the bin.
   - **1AVB:** counted only with PR > 200 ms (123 of 159 records).
   - **BBB:** counted only with QRS ≥ 120 ms (106 of 108 CLBBB, 104 of 109 CRBBB).
5. **Headline = the gate pair, scored as macro-recall** (`gate_balanced_accuracy`, as in agent 01's decision 2):
   - strict single-superclass MCQ (5 classes) and the cleaned 4-class rhythm MCQ (`--types gate`);
   - plus the full 15-type mix as the secondary score.
   - Report numeric types by MAE *and* against the "predict the median" baseline. On the seed-123 items (measured), a constant median guess already scores:

     | Type | Tolerance | Constant-median score |
     |---|---|---:|
     | QTc | ±30 ms | 77% |
     | QRS | ±20 ms | 52% |
     | PR | ±20 ms | 40% |
     | HR | ±10 bpm | 28% |

   - **Do not headline QTc or QRS numbers.** HR also gets ±5 bpm as a strict secondary (`within_half_tol`).
6. **Every items file carries blank-image controls (5% by default), and every eval also runs once with `--drop-images`.**
   - Base Glimmer answers "normal/sinus" without an image (Alp's plan, §4) [V].
   - The writeup should show the trained model abstains on blank paper and falls to chance without the image.
7. **Rendering at jury time:**
   - The renderer wraps ecg-image-kit through `kit_shim.py`, which seeds every RNG per image.
   - **The kit's own `--seed` does not seed `random` in single-file mode, and leaves numpy, imgaug and the font choice unseeded.** I read the code at commit 27b90f5 [V]; the effect is not yet measured.
   - The shim also stubs the handwriting module. That removes TensorFlow, Keras and spaCy from the install, and handwriting is a text-leak risk anyway (`HandwrittenText/generate.py:148-168`).
8. **Host the fold-9/10 500 Hz WFDB files on our HF eval dataset, with a SHA-256 list, and fall back to PhysioNet.**
   - PTB-XL is CC BY 4.0, so mirroring is allowed with credit [V].
   - The prototype fetches per record from PhysioNet today.
9. **Ask on Discord:** does fresh-item *generation* (rendering) count against the 30-minute "everything else" limit or the 2-hour eval limit? **[inf]** It falls under the 30 minutes.
   - Size the defaults for that: 500 items with ≥16 workers, about 5–10 min (estimate).
10. **Coordination with Alp and agent 01:**
    - The generator reads agent 01's `manifest_*.csv` directly in `--exclude-ids`, `--train-ids` and the scorer's `--frozen-ids`.
    - Agree the items/preds JSON shapes below.
    - `--train-ids research/01-data/out/manifest_train.csv` is the record- and patient-level contamination check.
    - The scorer reads `{"id", "content"}` predictions.
    - The item JSONL is a Halo chat row (`prompt` with an `{"type":"image"}` part) plus `answer`, so the same file can also train.
11. **The frozen eval and the fresh items must be built the same way.**
    - Agent 01's `manifest_test.csv` lists records, tasks, labels and render seeds, but no prompts.
    - If Alp's harness writes frozen-eval prompts with other wording, another option count or no abstain option, fresh items are not "of the same kind" and the two scores cannot be compared.
    - Either build the frozen eval with this generator (`--types gate`, a fixed seed, written once and frozen), or port its prompt and option rules into the harness.
12. **Measure the real kit before 10 Dec:** byte-identical images for the same seed, and seconds per image on a Modal CPU container. If the bytes differ, the fallback is "same items, same parameters, pixel-near-identical", backed by `images.sha256` and a perceptual hash. Say so in the writeup.

---

## 1. What the jury expects (quoted)

Sources:
- Notion guide pages saved 7 Dec 23:37: `scratchpad/web/notion/426c3dbe-…-812f….txt` is the Post-training page, `42bc3dbe-…-81fe….txt` is the Discord FAQ.
- Halo `competition` branch at `d182836` (fetched 8 Dec).
- `sources/discord.md`.

**What they do with a submission, in order** (Post-training page, lines 61–67) [V]:
> 1. Rerun your eval. We run your command on the base model and on your checkpoint, with the same sampling settings and 3 seeds. The numbers have to match what you reported, within noise.
> 2. Fresh items. We make new eval items of the same kind that nobody has seen, **from your eval's generator if it has one**, and otherwise we write them ourselves. We rerun the base model and yours on them. The gain has to hold there too. This catches a model fit to its own eval.
> 3. Contamination check. We look for exact and near-duplicate overlap between your training data and both your eval and the fresh items.
> 4. General check. … A clear drop in any of them costs points. A large drop disqualifies.
> 5. Data review. … random sample of 100 training rows …
> 7. Retrain. For the top 5 in each track, we retrain from your recipe and seed … then rerun steps 1 and 2.

**Scoring:** "Objective result on your eval and on the fresh items, as we measured it | 35" (Post-training line 77) [V].

**Eval mechanics** (Discord FAQ, "Post-training evaluation", lines 193–208) [V]:
- **Seeds and model:** "How do you pass the model and the seeds to my eval_command? Through your own interface. Define the arguments, document them, and we run your command as written, changing the model and the seed."
- **vLLM:** "Can my eval use a vLLM server? Yes, and we prefer it … a separate eval script that calls a vLLM endpoint on the same network, passed as VLLM_SERVER_URL. Your command can also start the server itself. Include the vLLM launch command."
- **Time limit:** "Yes, 2 hours (on vLLM) for one run of your eval on your model with one seed, grading included. The base-model run and engine start-up don't count. The 30-minute limit covers everything else except training."
- **Server:** "We run your launch line and your eval command as written, so you define the URL form, any API key and the chat template yourself. Loading a LoRA by its Hub ID is fine. The server runs in a separate vLLM image."
- **Installs:** "A pinned pip install at the start of the command counts as a patched image … The job can download … but can't upload anywhere except partner services."
- **Images:** "Stay on the 1.3.0 vLLM image … The one exception is the eval: it can serve from an upstream vLLM image pinned by digest."
- **Eval-only:** "eval command is ONLY an eval command with no training and no other stuff" (apsys, 7 Dec 21:25, `sources/discord.md:70`) [V].
- **Generators approved:** a procedural fresh-item generator was approved: "you can use bwrap 2 3 4 your intuition is correct" (apsys, 3 Dec 02:22, `sources/discord.md:12`) [V].

**Manifest fields** (`competition/submission.yaml`, section 5) [V]:

```yaml
finetune:
  eval_command: ""  # ONE command that scores a model. We run it on the base model and on yours, 3 seeds.
  eval_data: ""     # where your eval data is. Scores for the base model and yours go in result.baseline/.value
```

- `result.seed`, `result.repeats` (≥3) and `result.conditions` hold the sampling settings.
- `run.hardware` also covers the eval (FAQ line 206).
- Free text goes in `notes` and `limitations`.
- `extra` takes our own keys with quoted string values (AGENTS.md, "The manifest") [V].

**Repo and runtime constraints** (AGENTS.md) [V]:
- No file over 10 MB; changed files under 100 MB in total.
- Scripts are called through an interpreter.
- Outputs are written outside the repo tree.
- Downloads are public only, with no token.
- The rerun "installs nothing" from `pyproject.toml`, but a pinned pip install at the start of the command is allowed (FAQ).

**Image requests to vLLM:**
- vLLM 0.32 answers a training row's image part with HTTP 400. It needs `{"type":"image_url","image_url":{"url":"data:…"}}`, and null keys must be dropped (Halo `agent-docs/data/dataset-formats.md`, "Training rows on a chat server") [V].
- Halo's own `eval_env.py` refuses a non-text part in the user turn (`agent-docs/training-methods/async-grpo/evaluation.md`) [V]. **So our eval has to be a standalone OpenAI-client script, not `eval_env.py`.**

**Glimmer serving:**
- Without a reasoning parser, "the `to=self` header lands in the content and short turns end before an answer" (`agent-docs/models/muse-glimmer.md:43`) [V].
- vLLM flags: `--reasoning-parser muse_glimmer --tool-call-parser muse_glimmer --chat-template jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja` [V].
- The template's reasoning segment is `<|start|>assistant to=self<|message|>…<|eom|>` and the answer is `<|start|>assistant to=user<|message|>…<|eot|>` [V].
- **The scorer handles both shapes.**

**What a jury-runnable generator must look like** [inf, from the above]:
- one documented command that takes a seed and a size;
- public downloads only;
- pinned installs;
- finishes well inside 30 minutes;
- writes outside the repo;
- produces items the unchanged `eval_command` scores.

---

## 2. Domain knowledge: question taxonomy for a 12-lead ECG image

### 2.1 Clinical reference values used

| Topic | Value used | Source and status |
|---|---|---|
| Paper | 25 mm/s, 10 mm/mV; 1 small box = 40 ms, 1 large box = 200 ms; rate ≈ 300 / large boxes between R waves | LITFL ECG rate page and FIU course page [relayed]. AHA Part I (Kligfield 2007, doi:10.1161/CIRCULATIONAHA.106.180200) [not opened] |
| Rate | Sinus bradycardia: "Sinus rate <50 bpm" in the 2018 ACC/AHA/HRS guideline | ACC "Guidelines Made Simple 2018 Bradycardia", Table 3, p6 [relayed]. Kusumoto 2018, JACC 2019;74:e51 |
| Rate | Traditional adult cut-offs <60 / >100 bpm | LITFL [relayed] |
| Rate | **PTB-XL uses <60** | Measured: SBRAD median 49 bpm |
| Rhythm | AF: "(1) irregular R-R intervals …, (2) absence of distinct P waves, and (3) irregular atrial activity" | 2023 ACC/AHA/ACCP/HRS AF guideline, Table 4 [relayed, read in full by the sub-agent]. doi:10.1161/CIR.0000000000001193 |
| Rhythm | Flutter: "sawtooth flutter waves in the inferior leads"; atrial rate 250–350/min, typically 300; 2:1 conduction gives a ventricular rate of 150 | AF guideline (sawtooth) and MSD Manual (rates) [relayed] |
| PR | Normal 0.10–0.20 s (MSD) [relayed]. First-degree AV block: "PR interval >200 ms" | 2018 bradycardia guideline Table 3 [relayed] |
| AV block | Mobitz I/II and third-degree definitions | Same table [relayed]. PTB-XL has 2AVB n=1 and 3AVB n=2 in fold 10, so they are not scoreable |
| QRS | Complete RBBB/LBBB "QRS duration ≥120 ms" + V1/V6 morphology. Incomplete RBBB 110–119 ms. IVCD ">110 ms" without BBB morphology | 2018 bradycardia guideline Table 3 [relayed]. AHA Part III (Surawicz 2009, doi:10.1161/CIRCULATIONAHA.108.191095) [not opened] |
| QTc | Upper normal 450 ms men / 460 ms women (MSD: "350 to 450 msec in men and 360 to 460 msec in women") [relayed]. LITFL uses >440 men | AHA Part IV (Rautaharju 2009, doi:10.1161/CIRCULATIONAHA.108.191096) [not opened]: the 450/460 attribution to Part IV is **unverified** |
| QTc correction | Bazett over-corrects above 100 bpm and under-corrects below 60 bpm | LITFL [relayed] |
| Axis | Normal −30° to +90°; LAD −30° to −90°; RAD +90° to 180°; extreme −90° to 180° | MSD and LITFL [relayed]. LAFB −45° to −90° with QRS <120 ms (2018 guideline) [relayed] |
| Axis quadrant | I+ / aVF+ = 0° to +90° | LITFL [relayed] |
| Axis quadrant | I+ / aVF− = normal or LAD (lead II decides); I− / aVF+ = RAD; both negative = extreme | Standard teaching, **from memory, unverified** |
| LVH | Sokolow-Lyon SV1 + max(RV5,RV6) ≥ 35 mm; Cornell RaVL + SV3 > 28 mm men, > 20 mm women | LITFL [relayed]. AHA Part V (Hancock 2009, doi:10.1161/CIRCULATIONAHA.108.191097) [not opened]. **PTB-XL's LVH label is a cardiologist statement, not a voltage computation** |
| Ischemia | "J-point elevation ≥ 1 mm … in all leads other than V2 and V3"; V2–V3 thresholds depend on age and sex; ST shift "in two or more contiguous leads" | Fourth Universal Definition of MI (Thygesen 2018, Eur Heart J 40:237), body text [V] |
| Prior MI | Q waves "> 0.04 s" in several leads or lead groups are most specific | Same source [V] |
| Infarct territory | Inferior II, III, aVF; lateral I, aVL, V5–V6; septal V1–V2; anterior V3–V4; anteroseptal V1–V4; anterolateral V3–V6 + I, aVL | LITFL [relayed]. The ESC lead-group table is an image and was not readable |

The AHA/ACCF/HRS standardization Parts I–VI returned 403 at ahajournals, jacc and hrsonline, and Europe PMC lists them as not open access. The team should cite them as the canonical references and use the 2018 and 2023 guidelines for the numbers quoted above.

### 2.2 Question types (implemented in `ecgqa/templates.py` and `ecgqa/labels.py`)

**Pool** = eligible fold-10 records per class after cleaning and noise exclusion, with both PTB-XL+ feature files present (measured with the generator).

| Type | Asks | Label source | Answer format | Scoring | Difficulty | Needs image? | Fold-10 pool |
|---|---|---|---|---|---|---|---|
| `superclass_single` | Diagnostic class (5 options) | Strict single (agent 01): all diagnostic codes in one class, ≥1 at likelihood ≥ 50; NORM only with SR | Letter | Exact; macro-recall (headline), macro-F1 | hard | yes | NORM 755, STTC 235, CD 181, MI 180, **HYP 26** |
| `superclass_multi` | All classes that apply | Present = likelihood ≥ 50 or 0; classes with only 1–49 codes masked | Comma list | Per-item set F1 over unmasked classes; exact set | hard | yes | 435 multi-label + singles |
| `rhythm` | SR / AFIB / STACH / SBRAD | One PTB-XL rhythm code, checked against both 12SL and Uni-G rate | Letter | Exact; macro-recall (headline) | medium | yes | SR 1,359, AFIB 145, STACH 76, SBRAD 58 |
| `rate_category` | <60 / 60–100 / >100 | Consensus HR, ±5 bpm dead band | Letter | Exact | easy | yes | brady 217, normal 1,262, tachy 123 |
| `hr` | Heart rate | Mean of 12SL and Uni-G `HR_Ventr_Global` (agree within 5; paced dropped) | Number in bpm | ±10 bpm; ±5 strict; MAE | medium | yes | 2,128 |
| `regularity` | Regular / irregular | AFIB vs sinus without ectopy codes | Letter | Exact | easy | yes | irregular 145, regular 1,675 |
| `pr` | PR interval | Consensus PR within 20 ms, sinus only; AF/flutter without 12SL PR → "not measurable" | Number in ms, or "not measurable" | ±20 ms; abstain correct only on not-measurable gold | hard | yes | value 1,706, not measurable 136 |
| `qrs` | QRS duration | Consensus QRS within 20 ms | ms | ±20 ms; MAE | hard | yes | <120: 1,947, ≥120: 177 |
| `qtc` | QTc (Bazett) | Consensus `QT_IntBazett_Global` within 20 ms; wide QRS excluded | ms | ±30 ms; MAE (**weak**: median guess scores 77%) | hard | yes | 1,789 |
| `qtc_prolonged` | QTc prolonged? (sex in the stem) | Consensus QTc vs 450 (M) / 460 (F), ±15 ms dead band | Letter | Exact | hard | yes | yes 95, no 1,293 |
| `axis` | Normal / LAD / RAD / extreme | 12SL `R_AxisFrontal_Global` bin, ±10° dead band; Uni-G same bin | Letter | Exact | medium | yes | normal 1,686, LAD 141, **RAD 16, extreme 8** |
| `bbb` | None / LBBB / RBBB | CLBBB or CRBBB with QRS ≥ 120; "none" = no conduction code and QRS < 110 | Letter | Exact | medium | yes | LBBB 47, RBBB 49, none 1,569 |
| `avb1` | First-degree AV block? | 1AVB with PR > 200 vs sinus with PR 120–200 | Letter | Exact | medium | yes | yes 41, no 1,453 |
| `lvh` | LVH present? | PTB-XL LVH code vs NORM-only | Letter | Exact | hard | yes | yes 211, no 895 |
| `mi_territory` | Inferior / anteroseptal / anterior / lateral | Exactly one of IMI, ASMI, AMI, LMI | Letter | Exact | hard | yes | inferior 191, anteroseptal 132, **anterior 23, lateral 12** |
| control | Same stems on a blank page or empty ECG grid | None | Abstain letter / "not measurable" | Abstain = correct; never in the headline | — | the point of it | 5% of items |

**Fold-10 sizes** (measured): 2,198 records from 1,904 patients. Fold 9: 2,183 records from 1,942 patients. **No fold-9/10 patient appears in folds 1–8** (asserted on every run).

**Low-n classes:** with fewer than about 60 patients, a class's recall CI is wider than ±13 points [inf, binomial]. Report these with their n and do not headline them:
- HYP strict single-label: 26;
- RAD: 16;
- extreme axis: 8;
- anterior MI: 23;
- lateral MI: 12;
- LBBB / RBBB / 1AVB: 41–49 each.

**Left out on purpose:**
- AFLT: 2 clean records in fold 10.
- 2AVB and 3AVB: 1 and 2 records.
- WPW: 8 records.
- **ST elevation / acute STEMI:** PTB-XL has no acute-STEMI label. Its MI codes include old infarcts (`infarction_stadium`), and the INJ* codes are "subendocardial injury" with fewer than 25 records each.

### 2.3 What can and cannot be read from a paper image

**Readable in principle at 150–250 dpi** [inf, geometry]:
- At 200 dpi, 1 mm ≈ 7.9 px. An R-R interval of 800 ms is 20 mm ≈ 158 px.
- So the following are within reach of a VLM:
  - rate and regularity;
  - presence or absence of P waves;
  - wide vs narrow QRS;
  - BBB morphology in V1/V6;
  - axis from the polarity of I and aVF;
  - gross Q waves and high voltage.

**Marginal: exact intervals.**
- 40 ms is one small box, about 8 px.
- Glimmer turns each 28×28 px into one token (Alp's plan §2) [V], i.e. about 3.5 mm or 140 ms per token at 200 dpi.
- A ±20 ms PR or QRS answer needs sub-token precision, unless the model reads the grid explicitly or the image is cropped or zoomed [inf].
- So numeric interval items are "hard" and sit outside the headline.

**Not reliably readable:**
- **QTc:** needs the T-wave end plus a rate correction, and Bazett's bias.
- **Subtle ST shifts:** 1 mm = 0.1 mV ≈ 8 px, smeared further by photo blur.
- **Anything lost to crop or creases.**
- **Anything needing clinical context:** acute vs old MI, symptoms, a prior ECG for comparison.
- **The patient's sex**, which QTc and voltage thresholds need. The stem gives it.

**By design, nothing can be read from printed text:**
- no header, no QR code, no handwriting;
- lead names and the 25 mm/s and 10 mm/mV marks stay;
- PULSE printed HR and axis onto its images (ANALYSIS §4.2) [V], which is why we do not.

**Layout effect:**
- `full_mode` (the long rhythm strip) is drawn from II/II/V1/None.
- With no strip, each lead shows only 2.5 s, so rhythm questions get harder [inf].
- Keep it; the manifest records it per item, so accuracy can be split by layout.

---

## 3. Generator design

**Command** (implemented):

```bash
python run.py generate --split test --n 500 --seed 123 --style mixed --out fresh/items.jsonl \
  --data-dir <dir with ptbxl_database.csv, scp_statements.csv, 12sl_features.csv, unig_features.csv> \
  --train-ids research/01-data/out/manifest_train.csv --renderer kit --kit-dir <ecg-image-kit> --waveform-root /tmp/ptbxl500
```

It is `run.py`, not `python -m ecgqa.generate`, because `python3 -I` ignores the cwd. Both forms work from the repo without `-I`.

| Requirement | How it is met |
|---|---|
| **Determinism by seed** | Every choice comes from `sha256(seed\|purpose\|key)`: record order, class extras, stems, languages, distractor order, styles, render seeds and image names. Never `hash()` or set order. Same arguments give byte-identical `items.jsonl` and identical `images.sha256` with the placeholder renderer (**unit test; measured on real metadata, 500 items**). |
| **Splits** | `--split test` = fold 10, `--split val` = fold 9. Patient-level: asserts no fold-9/10 patient is in folds 1–8. `--train-ids` aborts on any shared record *or patient*. `--exclude-ids` drops listed records. Both read plain id lists or agent 01's `manifest_*.csv`. Noisy records (`electrodes_problems`, `burst_noise`) are always out. |
| **Fresh rendering** | Per-item style parameters (resolution, grid colour, columns, rhythm strip, rotation, noise, crop, wrinkles, colour temperature) from our RNG. `--style clean\|scan\|photo\|mixed`. ecg-image-kit is driven through `kit_shim.py` with every RNG seeded per image and all `--deterministic_*` switches set. |
| **Output format** | `items.jsonl`: `prompt` = Halo chat messages with `{"type":"image","image":"images/<sha>.png"}` plus text (trainable as is). The gold answer sits outside the messages. `infer.py` converts images to `image_url` data URIs for vLLM. |
| **Paraphrases** | 15 types. Eval pool: 3–5 EN stems per type, 1–2 TR stems per type, 2–3 instruction lines per kind. A separate train pool. Disjointness is unit-tested. `--lang en\|tr\|mixed`; **EN only for the headline**, TR as a robustness slice. |
| **Option shuffling** | Distractors are shuffled. **The gold letter is assigned cyclically per type**, so A/B/C/… are equally often correct (manifest `gold_position_counts`; unit-tested to differ by ≤1). The "cannot be determined" option is always last and never shuffled. |
| **Abstain / unreadable** | Abstain option on every MCQ (switch off with `--no-abstain-option`). "Not measurable" is a valid numeric answer, correct only on PR-less AF, flutter and paced records. Blank-image controls are 5% by default (`--controls-frac`), half grid-only paper and half an empty page. |
| **Text-leak guard** | (1) Renderer config asserts header, QR, handwriting and fully_random are off. (2) The shim refuses those flags. (3) `leak_check` refuses a stem that names only the gold option. It caught three real stems, which were rewritten. (4) Image file names are a sha256 prefix, so no id, class or style leaks. (5) No ecg_id in the prompt text (tested). |
| **Contamination guard** | Record and patient overlap with `--train-ids`. Exact and 8-gram (≥80%) near-duplicate prompt overlap with `--train-jsonl`, written to the manifest; `--fail-on-overlap` aborts. Disjoint template pools. Image-level perceptual hashing is **not implemented**; images are always fresh renders, so pixel duplicates are not expected [inf]. |
| **Class balance** | Equal share per balance class within each type. A short class hands its share to the others, and the shortfall is written to the manifest. `--allow-repeat` re-renders records when a type runs dry. Numeric types balance over clinical bins (HR <60 / 60–100 / >100, PR ≤200 / >200 / not measurable, and so on). |
| **Manifest** | Generator version, arguments, split, fold, seed, SHA-256 of every input CSV, template-pool SHA-256, renderer name and kit commit, label rules, allocation, per-type class counts, shortfalls, gold-letter counts, unique records and patients, text overlap, SHA-256 of `items.jsonl` and of the image list. Plus `images.sha256`. |

**Default mix** (`--types default`, weights):
- superclass_single 3, rhythm 3, hr 2;
- 1 each for the other MCQ and numeric types;
- 0.5 for qtc and qtc_prolonged.

`--types gate` gives superclass_single plus rhythm only, mirroring the 9 Dec gate.

**Scorer** (`ecgqa/score.py`):

*Parsing*
- Take the last `to=user` segment, strip `<|…|>` tokens and `<think>` blocks, then take the **last** `Answer:` line (also `Cevap:`). Reasoning text is never searched.
- Missing, empty or ambiguous answers count as **wrong** and are reported as `unparsed` / `ambiguous`; nothing leaves the denominator. Ambiguous means: two option letters, a range like "70–80", or a letter whose text names another option.
- Seconds are converted to ms ("0.16 s" → 160).

*Metrics*
- Per type: accuracy, macro-F1, per-class recall, balanced accuracy, prediction distribution, MAE and median error for numeric types, mean F1 for multi-label.
- Accuracy by gold letter and the distribution of predicted letters (position bias).
- Blank-control abstain rate and "says normal" rate.
- Baselines computed from the items alone: uniform, majority, always-normal, predict-median.

*Headline and CIs*
- Headline: the mean over types (controls excluded), plus the gate mean.
- 95% CIs from a percentile bootstrap **over patients** (1,000 resamples, seed = eval seed).

---

## 4. How a judge runs it

### 4.1 The frozen eval (`finetune.eval_command`)

**vLLM launch line** (in SUBMISSION.md; the server runs in the vLLM image) [inf: assembled from muse-glimmer.md and checkpoints.md; check every flag on the 1.3.0 vLLM image before the 9 Dec pilot]:

```bash
vllm serve meta-models/Muse-Glimmer-30B --revision <base commit> \
  --enable-lora --max-lora-rank 64 --lora-modules ecg=<org>/<adapter-repo> \
  --chat-template jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja \
  --reasoning-parser muse_glimmer --tool-call-parser muse_glimmer --enable-auto-tool-choice \
  --max-model-len 16384 --seed 0
```

**Eval command** (one line, eval only; outputs outside the repo):

```bash
python <path>/run.py eval --items <eval_data>/items.jsonl --model ecg --seed 1 --out-dir /tmp/ecg-eval
```

- The judge swaps `--model ecg` for the base model's served name and `--seed` for 1, 2 and 3.
- `eval_data` is a public HF dataset tarball holding `items.jsonl`, `images/` and `manifest.json`. A pinned download step can sit inside the same command (FAQ: downloads allowed).
- Output: `metrics_<model>_s<seed>.json` (schema in §4.3), `preds_*.jsonl` and `rows_*.jsonl`.
- Add a second invocation with `--drop-images` for the "answers without looking" control. It belongs in the writeup, not the headline.

### 4.2 Fresh items (step 2): one documented command

Proposed `fresh.sh <seed> <n>`, to be written in the fork [inf]. It does:
1. pip install the pinned kit dependencies (numpy<2, scipy, matplotlib, wfdb, imgaug 0.4.0, opencv-python-headless, scikit-image, imageio, imutils, qrcode, pyyaml), but not TensorFlow or spaCy (stubbed);
2. `git clone` ecg-image-kit at a pinned commit;
3. download the four metadata CSVs (PhysioNet, SHA-256 checked) and the drawn 500 Hz records (HF mirror, else PhysioNet);
4. `run.py generate --split test --train-ids manifest_train.csv --seed $1 --n $2 --style mixed --renderer kit`;
5. print the manifest summary.

The judge then runs the **same** eval command with `--items /tmp/fresh/items.jsonl`. Adding `--frozen-ids manifest_test.csv` reports the seen-record vs unseen-record slice.

### 4.3 Runtime

| Step | Number | Status |
|---|---|---|
| Generate 500 items, placeholder images, this Mac | 4–24 s wall (warm vs cold file cache; most of it parsing the two ~93 MB feature CSVs) | measured |
| Kit render, per image on an M2 | 0.72 s plain, 2.65 s augmented, 7.75 s everything (ANALYSIS §4) | measured earlier by the team |
| Kit render, mixed style, 500 images | ≈ 21 CPU-minutes (mean ≈ 2.5 s/image, handwriting off) | estimate |
| Kit render on a 16–32 core node | 1–2 min wall | estimate |
| Waveforms | 500 records × (.hea + ~120 kB .dat) ≈ 60 MB | estimate |
| Pip install of kit dependencies | 2–5 min | estimate |
| **Whole fresh-item generation** | **≈ 5–10 min on a ≥16-core node; 25+ min on 1 core.** Fits the 30-minute "everything else" budget only with parallel workers | estimate; **measure on Modal CPU** |
| vLLM eval, 500 items, 1×B200, reasoning "low" | ≈ 5–10 min per seed. Prefill: 500 × ≤4.2k tokens ≈ 2M tokens. Decode: 500 × ≤800 tokens ≈ 0.4M tokens | estimate |
| vLLM eval, reasoning "high" | ≈ 15–30 min per seed. Either way far inside the 2-hour limit, so 1,000–2,000 items per run is affordable | estimate |

**Metrics JSON** (top level):

```text
n_items, n_real, n_controls, missing_predictions,
headline_macro_over_types, headline_ci95, gate_types, gate_mean, gate_balanced_accuracy,
overall_item_accuracy, not_ok_rate,
per_type{<type>: n, accuracy, ci95_accuracy, unparsed, ambiguous, abstained,
         macro_f1, recall_per_class, balanced_accuracy, pred_distribution | mae_parsed, median_abs_err_parsed, within_half_tol | mean_f1},
controls{n, abstain_rate, says_normal_rate, abstain_rate_by_kind},
position_bias{accuracy_by_gold_letter, gold_letter_counts, predicted_letter_counts},
baselines{<type>: uniform_random, majority_class, always_normal | predict_median},
bootstrap{resamples, unit: patient, seed, method},
slices_vs_frozen_eval{records_in_frozen_eval, records_not_in_frozen_eval}   # only with --frozen-ids
```

- Put `gate_balanced_accuracy` in `result.value` / `result.baseline`, with `repeats: 3` and the seed in `result.seed`.
- `result.conditions`: "temperature 0, reasoning low, max_tokens 4096, 1×B200, items sha256 …".

---

## 5. Prototype (`research/03-question-generator/`)

| File | What |
|---|---|
| `run.py` | Launcher with `generate`, `infer`, `score` and `eval` (= infer + score); works under `python3 -I` |
| `ecgqa/labels.py` | PTB-XL / PTB-XL+ (12SL and Uni-G) loading, the patient-split assertion, every cleaned label rule aligned with `research/01-data.md` (`LABEL_RULES` is copied into the manifest) |
| `ecgqa/templates.py` | 15 question types, option texts in EN/TR, aliases, eval and train stem pools, instruction lines |
| `ecgqa/generate.py` | The CLI: allocation, balanced picking, cyclic gold positions, controls, leak and contamination guards, manifest |
| `ecgqa/render.py` | Renderer interface: `PlaceholderRenderer`, `BlankRenderer` (grid / white), `KitRenderer` (batched, PhysioNet per-record fetch) |
| `ecgqa/kit_shim.py` | Runs inside the kit's environment: seeds random, numpy and imgaug per image; sorts `os.listdir`; stubs handwriting; refuses leak flags. **Not run against the real kit** |
| `ecgqa/infer.py` | Stdlib OpenAI-compatible client: data-URI images, `--drop-images`, per-request seed (Halo's sha256 rule), `chat_template_kwargs.reasoning_effort`, `--resume` |
| `ecgqa/score.py` | Parser, metrics, baselines, patient bootstrap |
| `tests/` | 37 unittest cases: synthetic fixture plus an optional real-data test (`ECGQA_DATA_DIR`). Determinism, folds and patients, contamination abort, exclude-ids, disjoint pools, balanced gold letters, controls, opaque image names, leak check, overlap counting, manifest hashes, parser cases (raw `to=self`, reasoning-only, `<think>`, Turkish label, letter/text conflict, ranges, seconds, abstain), F1, bootstrap, baselines, an end-to-end generate → infer → score run against a mock HTTP server, kit plumbing against a fake kit |
| `scratch_analysis/` | The scripts behind the measured label numbers in §2 and Decision 4 |

**Run:**

```bash
cd research/03-question-generator
ECGQA_DATA_DIR=<dir with the 4 CSVs> python3 -I -m unittest discover -s tests -v
python3 -I run.py generate --split test --n 500 --seed 123 --out /tmp/fresh/items.jsonl --data-dir <dir> --renderer placeholder
```

**Result** (measured): 37 tests OK in about 12 s.

**Real metadata, 500 items, seed 123:** no shortfall, 424 unique records, 410 unique patients.

**Two separate process runs** with the same arguments (measured):
- `--train-ids research/01-data/out/manifest_train.csv`: passes with no record or patient overlap (18,829 rows from folds 1–8).
- Identical `items_sha256` and identical `images.sha256`, so determinism holds across processes, not only within one.

**Inputs:** PTB-XL 1.0.3 `ptbxl_database.csv` and `scp_statements.csv`, and PTB-XL+ 1.0.1 `12sl_features.csv` and `unig_features.csv`. All SHA-256 values match PhysioNet's `SHA256SUMS.txt` (measured).

**Trivial strategies on those items** (measured):

| Strategy | Headline | Gate |
|---|---:|---:|
| Always "A" | 0.253 | 0.227 |
| Always the normal option | 0.301 | 0.227 |
| Abstain on everything | 0.021 | — |

- "Abstain on everything" scores 1.0 on the controls.
- Cyclic gold positions hold position-only strategies to chance on every MCQ type.

**Not done:**
- the real kit run and its determinism check;
- the PULSE-style multi-label AUC (needs per-class yes/no log-probs; Alp's harness can add it);
- image perceptual-hash contamination checks.

---

## 6. Pitfalls and how the design handles them

- **Answer-format gaming:**
  - "A or B", listing every option, ranges, and a letter whose text names another option all score 0 and are counted (`ambiguous`).
  - Only the last `Answer:` line counts, and reasoning is never searched.
  - Report `not_ok_rate`: a trained model should drive it near 0, so a falling score caused by format failures shows up separately.
- **Position bias:**
  - LLMs prefer certain option letters (Zheng et al., "Large Language Models Are Not Robust Multiple Choice Selectors", ICLR 2024, arXiv:2309.03882 [not opened]).
  - Gold letters are cyclic, distractors shuffled, and the abstain option always last.
  - The scorer reports accuracy by gold letter and the predicted-letter distribution.
- **The NORM-heavy prior:**
  - Fold 10 is 41% NORM by the loose single-label count (912 of 2,198, measured).
  - Balanced sampling makes the always-normal baseline 20% on superclass and 25% on rhythm.
  - Macro-F1 and balanced accuracy go next to accuracy.
  - The real class mix stays visible in the manifest.
- **"Says normal without the image":**
  - Base Glimmer answers NORM and sinus with no image (Alp's plan §4) [V].
  - Controls: blank grid and blank page items (abstain expected) plus the `--drop-images` run.
  - A model that has learned the task should abstain on blanks and score near the baselines without images.
  - Vision benchmarks are known to be partly solvable without the image (Chen et al., MMStar, arXiv:2403.20330 [not opened]).
- **Weak numeric tolerances:** a constant median guess scores 77% on QTc (±30 ms) and 52% on QRS (±20 ms) (measured). Report skill over the `predict_median` baseline, or MAE, and keep these out of the headline.
- **Label noise:** the rhythm cross-check drops records whose PTB-XL rhythm disagrees with 12SL HR; the axis label comes from 12SL with dead bands. Rhythm label errors in PTB-XL: Doggart & Kennedy, CinC 2022 (ANALYSIS §4) [V via ANALYSIS].
- **Small classes:** reported with n and CI; not in the headline.
- **Same records in frozen eval and fresh items:** this happens by design (Decision 2): agent 01's test manifests cover almost all of fold 10. The scorer's `--frozen-ids` slice separates items on frozen-test records from items on unseen records, so record memorisation would show as a gap between the two slices.
- **The jury reruns with their own seed:** that changes records, stems, distractors and renders, but not the label rules or template pools. "Fresh" therefore means new records, new renders and new wording within the same distribution [inf]. That matches "new eval items of the same kind".
- **Reasoning budget:**
  - With Glimmer's default "high" reasoning, short `max_tokens` cut the reasoning before any answer, and the cut answer is scored wrong.
  - The client sends `reasoning_effort: low` and `max_tokens: 4096`.
  - Pin these in `result.conditions`. The jury runs "the same sampling settings".

---

## 7. Open items

1. **Discord:** does fresh-item generation count against the 30-minute limit? Is `extra.fresh_items_command` the right place to declare the generator?
2. **Alp:**
   - build the frozen eval with this generator, or match its prompt, option and abstain rules (Decision 11);
   - his frozen-eval ids: agent 01's `manifest_test.csv` works as is;
   - whether his harness adopts this items/preds format or an adapter;
   - the train-pool import in the data builder.
3. **Real kit:**
   - determinism (same seed, same bytes);
   - speed on Modal CPU;
   - dependencies install without TensorFlow (the shim's stub);
   - argparse handling of negative `-rot` (the shim passes `abs()`; the kit draws the sign itself when not deterministic). [Untested.]
4. **Whoever writes the AHA citations:** open AHA Parts III–V in a browser to confirm the 450/460 ms QTc and the BBB wording.

## 8. Sources

**Competition and Halo**
- Notion guide, Post-training page and Discord FAQ, saved 7 Dec 23:37 in `scratchpad/web/notion/`.
- `sources/discord.md` (lines 12 and 70).
- Halo `competition` branch at `d18283633f241412d888c2d9a3c3858698be38bd`:
  - `competition/submission.yaml`, `AGENTS.md`;
  - `agent-docs/models/muse-glimmer.md`, `agent-docs/data/dataset-formats.md`;
  - `agent-docs/training-methods/async-grpo/evaluation.md`;
  - `human-docs/checkpoints.md`;
  - `jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja`.

**Data**
- PTB-XL 1.0.3, https://physionet.org/content/ptb-xl/1.0.3/ (Wagner et al., Sci Data 2020, doi:10.1038/s41597-020-0495-6).
- PTB-XL+ 1.0.1, https://physionet.org/content/ptb-xl-plus/1.0.1/ (Strodthoff et al., Sci Data 2023, doi:10.1038/s41597-023-02153-8).
- PTB-XL benchmark: Strodthoff et al., IEEE JBHI 2021, doi:10.1109/JBHI.2020.3022989 [not opened].
- ECG-QA (template QA over PTB-XL, 70 templates, CC BY 4.0): Oh et al., NeurIPS 2023 D&B, arXiv:2306.15681 [search result].

**Rendering**
- ecg-image-kit, https://github.com/alphanumericslab/ecg-image-kit, commit 27b90f5, BSD-3. Read: `gen_ecg_image_from_data.py:21-81, 100-200`, `extract_leads.py`, `HandwrittenText/generate.py:142-168`, `requirements.txt`.
- Shivashankara et al., Physiol Meas 2024 [not opened].

**Clinical**
- 2018 ACC/AHA/HRS bradycardia guideline: https://www.acc.org/-/media/Non-Clinical/Files-PDFs-Excel-MS-Word-etc/Guidelines/2018/Guidelines_Made_Simple_2018_Bradycardia.pdf [relayed].
- 2023 ACC/AHA/ACCP/HRS AF guideline: https://my.clevelandclinic.org/-/scassets/files/org/heart/depts/arrhythmia/2023-acc-aha-accp-hrs-guidelines-for-afib.pdf [relayed].
- Fourth Universal Definition of MI: https://academic.oup.com/eurheartj/article/40/3/237/5079081 [V, body text].
- MSD Manual Professional, Electrocardiography: https://www.msdmanuals.com/professional/cardiovascular-disorders/cardiovascular-tests-and-procedures/electrocardiography [relayed].
- MSD Manual, Atrial flutter: https://www.msdmanuals.com/professional/cardiovascular-disorders/specific-cardiac-arrhythmias/atrial-flutter [relayed].
- LITFL ECG library pages on rate, axis, QT, LVH, inferior and anterior MI: https://litfl.com/ecg-library/ [relayed].
- AHA/ACCF/HRS standardization Parts I–VI (Kligfield 2007, Mason 2007, Surawicz 2009, Rautaharju 2009, Hancock 2009, Wagner 2009; DOIs in §2.1) [not opened: 403].

**Methods**
- Zheng et al., arXiv:2309.03882 [not opened].
- Chen et al., MMStar, arXiv:2403.20330 [not opened].

---

**Note on files:**
- This Mac's data volume is 97% full (16 GiB free, measured), and iCloud is evicting Desktop files to "dataless" stubs.
- Reading an evicted file failed with `EDEADLK`, inside the sandbox and outside it. `brctl download` did not bring the files back.
- Evicted so far: this folder's first copy, `CONTEXT.md` and `ANALYSIS-2026-12-07.md`.
- The prototype was rebuilt and tested in `scratchpad/qgen-work/`, then copied here.
- **Freeing disk space or pinning the folder ("Keep Downloaded") avoids losing access again.**
