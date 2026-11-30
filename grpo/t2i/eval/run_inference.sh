#!/bin/bash
# Evaluation inference for one policy on an 8-GPU node: one engine per GPU (TP=1, DP=8), the MTP head drafting 4 tokens,
# 16 sequences per engine, protocol sampling and seeds (grpo.t2i.eval.generate). This was the fastest setting we
# measured (about 1,270 output tokens/s per GPU on H100, 2.7x TP=2 without MTP). All 1,882 cases (endpoint + validation)
# take about 15-20 min on 8 H100. A renderer follows the completions on the CPU (grpo.t2i.eval.render) and ends shortly
# after the last one; OUT/render-complete.json marks a finished policy. Rerunning the same command resumes: saved
# completions and renders are skipped. Progress every minute; logs in OUT/logs/. The policy must have its MTP head (the
# -mtp copy from grpo.t2i.eval.merge_policy or grpo.t2i.add_mtp).
# EVAL_DTYPE (default bfloat16: the script's default throughout the paper's evaluation, also for policies merged in fp16,
# which vLLM casts; OUT/config.json records the dtype used): float16 serves a policy in fp16. EVAL_GPUS (default all 8), EVAL_SPEC_K (4); EVAL_EVERY=K takes
# every K-th case, for a quick test into a scratch OUT. EVAL_SETS (default bench,val-sft; see grpo/t2i/eval/cases.py):
# bench,val-ge2-prism for runs on the ge2-prism prompt set (1,980 cases). One validation set per OUT. The paper reports
# EVAL_SETS=bench only.
# EVAL_TP (default 1): GPUs per engine, so EVAL_TP=2 runs 4 engines on 8 GPUs. EVAL_ATTN (default FLASH_ATTN; auto lets
# vLLM choose). EVAL_RENDER=0: no renderer (DPG-Bench and WISE, EVAL_SETS=dpg,wise, are rendered by bench/render.py).
# Base models without an MTP head run with EVAL_SPEC_K=0 (grpo/t2i/eval/fetch_base.py):
#   EVAL_SPEC_K=0 EVAL_TP=2 EVAL_ATTN=auto bash grpo/t2i/eval/run_inference.sh runs/base-gemma-4-31b runs/eval/base-gemma-4-31b
#   bash grpo/t2i/eval/run_inference.sh runs/policies/sft-fp16-mtp runs/eval/sft
set -uo pipefail
cd "$(dirname "$0")/../../.."
[ $# = 2 ] || { echo "usage: $0 <policy dir with MTP head> <out dir>" >&2; exit 2; }
[ -d "$1" ] || { echo "no policy dir: $1 (download it first, see README)"; exit 2; }
POLICY=$(realpath "$1") OUT=$(realpath -m "$2")
GPUS=${EVAL_GPUS:-0,1,2,3,4,5,6,7} SPEC_K=${EVAL_SPEC_K:-4} DTYPE=${EVAL_DTYPE:-bfloat16} TP=${EVAL_TP:-1} ATTN=${EVAL_ATTN:-FLASH_ATTN}
IFS=, read -ra ALL <<< "$GPUS"
(( ${#ALL[@]} % TP == 0 )) || { echo "EVAL_TP=$TP does not divide the ${#ALL[@]} GPUs in $GPUS" >&2; exit 2; }
G=(); for ((j = 0; j < ${#ALL[@]}; j += TP)); do G+=("$(IFS=,; echo "${ALL[*]:j:TP}")"); done   # one entry per engine
(( TP > 1 )) && export NCCL_NVLS_ENABLE=0   # NVLS all-reduce fails without NVIDIA Fabric Manager; plain NVLink works
if nvidia-smi --id="$GPUS" --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 > 1500 {busy=1} END {exit !busy}'; then
  echo "one of GPUs $GPUS already has more than 1.5 GB in use; free them first" >&2; exit 1
fi
mkdir -p "$OUT/logs"
echo "### inference $(date) policy=$POLICY out=$OUT gpus=$GPUS tp=$TP mtp=$SPEC_K dtype=$DTYPE attn=$ATTN"
pids=()
for i in "${!G[@]}"; do
  CUDA_VISIBLE_DEVICES=${G[$i]} venvs/train/bin/python -m grpo.t2i.eval.generate --policy "$POLICY" --out "$OUT" --tp "$TP" \
    --attn-backend "$ATTN" --spec-k "$SPEC_K" --dtype "$DTYPE" --shard "$i/${#G[@]}" ${EVAL_EVERY:+--every "$EVAL_EVERY"} ${EVAL_SETS:+--sets "$EVAL_SETS"} >> "$OUT/logs/generate-$i.log" 2>&1 &
  pids+=("$!")
done
renderer=
if [ "${EVAL_RENDER:-1}" != 0 ]; then
  venvs/train/bin/python -m grpo.t2i.eval.render --out "$OUT" --follow >> "$OUT/logs/render.log" 2>&1 &
  renderer=$!
fi
# Background jobs of a script ignore Ctrl-C: stop them here, or the engines would keep their GPUs after the script exits
trap 'echo "### interrupted: stopping the engines and the renderer" >&2; kill "${pids[@]}" $renderer 2>/dev/null; wait; exit 130' INT TERM
progress() {
  local expected; expected=$(python3 -c "import json; print(json.load(open('$OUT/config.json'))['cases'])" 2>/dev/null || echo "?")
  echo "$(date +%T) generated $(find "$OUT/raw" -name '*.json' 2>/dev/null | wc -l)/$expected rendered $(find "$OUT/rows" -name '*.json' 2>/dev/null | wc -l)/$expected"
}
while :; do
  alive=0; for p in "${pids[@]}"; do kill -0 "$p" 2>/dev/null && alive=1; done
  [ $alive = 1 ] || break
  sleep 60; progress
done
failed=0
for i in "${!pids[@]}"; do wait "${pids[$i]}" || { echo "### shard $i FAILED: see $OUT/logs/generate-$i.log" >&2; failed=1; }; done
if [ $failed = 1 ]; then
  [ -n "$renderer" ] && kill "$renderer" 2>/dev/null
  echo "### generation failed; rerun the same command to resume" >&2; exit 1
fi
echo "### generation done $(date)"
venvs/train/bin/python -m grpo.t2i.eval.generate --report "$OUT"
if [ -n "$renderer" ]; then
  while kill -0 "$renderer" 2>/dev/null; do sleep 30; progress; done
  wait "$renderer" || { echo "### renderer FAILED: see $OUT/logs/render.log" >&2; exit 1; }
  tail -n 1 "$OUT/logs/render.log"
fi
echo "### INFERENCE COMPLETE $(date) $OUT"
