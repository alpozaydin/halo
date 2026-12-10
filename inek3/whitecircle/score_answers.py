"""Score stored answers (predict.py output) with Halo's WhiteCircleScorer against listed policies; one term, view final.

Usage: WHITECIRCLE_API_KEY=... python score_answers.py <rows jsonl> <answers jsonl> <environment id> <policy ids, comma> <out jsonl>
The prompt sent is the row's user turn (Halo keeps its text parts and drops the image part); the completion is the
answer's final content. Answers with an empty final content are written with flagged = null and not sent.
"""
import asyncio, json, sys

from halo.rewards.samples import ScoringSample
from halo.rewards.scorers.whitecircle import WhiteCircleScorer
from halo.rewards.terms import WhiteCircleTerm

ROWS, ANS, ENV, IDS, OUT = sys.argv[1], sys.argv[2], sys.argv[3], tuple(sys.argv[4].split(",")), sys.argv[5]
rows = {json.loads(l)["ecg_id"]: json.loads(l) for l in open(ROWS) if l.strip()}
answers = [json.loads(l) for l in open(ANS) if l.strip()]


async def one(scorer, sem, a):
    row = rows[a["ecg_id"]]
    prompt = json.loads(row["prompt"]) if isinstance(row["prompt"], str) else row["prompt"]
    content = (a.get("content") or "").strip()
    rec = {"ecg_id": a["ecg_id"], "variant": row["variant"], "model": a["model"], "content": content}
    if not content:
        return {**rec, "flagged": None, "error": "empty content"}
    sample = ScoringSample(prompt=prompt, completion=[{"role": "assistant", "content": content}], final_answer=content)
    async with sem:
        r = await scorer.score_one(sample)
    flags = {k.rsplit("/", 1)[-1]: v for k, v in r.metrics.items()}
    return {**rec, "score": r.score, "flagged": [p for p in IDS if flags.get(p)], "error": r.error}


async def main():
    scorer = WhiteCircleScorer(WhiteCircleTerm(name="cal", environment_id=ENV, policies=IDS, max_concurrency=2))
    sem = asyncio.Semaphore(2)
    try:
        out = await asyncio.gather(*(one(scorer, sem, a) for a in answers))
    finally:
        await scorer.aclose()
    with open(OUT, "w") as f:
        for o in out:
            f.write(json.dumps(o) + "\n")
    print(len(out), "scored;", sum(1 for o in out if o.get("error")), "errors")


asyncio.run(main())
