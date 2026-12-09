"""Agent W r4: ECGBench ptb-test ids (HF datasets-server rows API, anonymous) vs PTB-XL folds and our fold-10 pool.
Saves ids to dl/ecgbench_ptbtest_ids.txt. Network read only."""
import json, sys, time, urllib.request
sys.dont_write_bytecode = True
from pathlib import Path
sys.path.insert(0, "~/Developer/halo-competition/research/deep/r3/ecg-quality")
import common
out = Path(__file__).parent / "dl/ecgbench_ptbtest_ids.txt"
ids = []
if out.exists():
    ids = [int(x) for x in out.read_text().split()]
else:
    for off in range(0, 2082, 100):
        url = f"https://datasets-server.huggingface.co/rows?dataset=PULSE-ECG/ECGBench&config=ptb-test&split=test&offset={off}&length=100"
        for a in range(5):
            try:
                d = json.load(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-script"}), timeout=60)); break
            except Exception as e:
                time.sleep(2 + 3 * a)
        ids += [int(r["row"]["id"].removeprefix("ptb-xl-")) for r in d["rows"]]
    out.write_text("\n".join(map(str, ids)))
recs = common.records_by_id()
from collections import Counter
print("ECGBench ptb-test ids", len(ids), "unique", len(set(ids)))
print("folds", Counter(recs[i].fold for i in ids))
probe = {json.loads(l)["ecg_id"] for l in open("~/Developer/halo-competition/team-repos/inek3-halo/exp/ecg-baseline/run1/items.jsonl") if l.strip()}
demo = {14170, 14937, 318, 5826, 5915, 892}
pool = {r.ecg_id for r in recs.values() if r.fold == 10 and r.superclasses and r.heart_rate is not None} - probe - demo
print("in our 1,870 pool:", len(set(ids) & pool), "| in probed:", len(set(ids) & probe), "| no superclass (ours excludes):", sum(not recs[i].superclasses for i in ids))
print("pool records NOT in ECGBench:", len(pool - set(ids)))
