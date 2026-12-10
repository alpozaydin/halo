#!/usr/bin/env bash
# Usage: score_e2e.sh <items.jsonl> <tag>  -- predict.py against stub_oracle (ecg-lora) and r2-serving's stub (glimmer-base)
set -euo pipefail
W=/private/tmp/claude-501/s/393081859589/scratchpad/r2gen
V=$W/../venv-eik/bin/python
F=/Users/egemert/Developer/halo-competition/research/deep/r2-generator/fresh
ITEMS=$1; TAG=$2
$V -I $F/stub_oracle.py --items "$ITEMS" --port 8131 --skill 0.6 --truncate-every 10 --no-logprobs-every 7 --require-no-system > $W/out/stub-oracle-$TAG.log 2>&1 &
ORACLE=$!
trap 'kill $ORACLE' EXIT
sleep 3
for spec in "8131 ecg-lora tuned" "8022 glimmer-base base"; do
  set -- $spec
  $V -I $W/scripts/run_module.py $W/checkout inek3.ecg.predict --rows "$ITEMS" --out $W/out/preds-$TAG-$3.jsonl \
    --base-url http://127.0.0.1:$1/v1 --model $2 --conditions image,text_only,blank,shuffled --max-tokens 1536 --workers 8 --seed 1 2>&1 | tail -1
done
