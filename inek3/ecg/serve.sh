#!/usr/bin/env bash
# The vLLM launch line for our ECG eval (the jury runs it as written, in Halo's vLLM 1.3.0 image, from the repo root):
#
#   bash inek3/ecg/serve.sh                       # base Glimmer only, served as "base"
#   bash inek3/ecg/serve.sh <adapter Hub id or folder>  # base as "base" plus our LoRA served as "ecg"
#
# Then, from the same checkout (any machine that reaches the server):
#   VLLM_SERVER_URL=http://<host>:8000/v1 python -m inek3.ecg.run_eval --model <base|ecg> --seeds <seed> \
#       --rows hf:<org>/<eval dataset>@<rev>:test.jsonl --controls hf:<org>/<eval dataset>@<rev>:test-controls.jsonl \
#       --prevalence <prevalence.json written from the final train.jsonl, committed with the adapter> --out runs/<model>
#
# The chat template is Halo's Glimmer template plus the answer_route kwarg our eval command sends (forced answer
# route, decision D14); without it the first answer stops run_eval. Both parsers keep the " to=user" header and any
# reasoning out of the answer text. The LoRA has rank 64.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
GLIMMER_REVISION=1297fd7dfeac4598948a5d15886968435c81c2b7
ARGS=(meta-models/Muse-Glimmer-30B --revision "$GLIMMER_REVISION" --served-model-name base
      --chat-template inek3/ecg/muse-glimmer-ecg-route.jinja --max-model-len 8192
      --limit-mm-per-prompt '{"image": 1}' --reasoning-parser muse_glimmer --tool-call-parser muse_glimmer
      --port "${PORT:-8000}")
if [ $# -ge 1 ]; then
  ADAPTER=$1
  ARGS+=(--enable-lora --max-loras 1 --max-lora-rank 64 --lora-modules "ecg=${ADAPTER}")
fi
exec vllm serve "${ARGS[@]}"
