#!/bin/bash
# GenEval2 scores for evaluated policies on an 8-GPU node: grpo.t2i.eval.score_geneval on every GPU, each with its own
# Qwen3-VL-8B judge and one shard of the GenEval2 images of all the given OUTs. Needs runs/geneval2/evaluation.py and
# runs/geneval2/Qwen3-VL-8B-Instruct (see docs) and the policies fully rendered. Rerunning resumes (saved scores are
# skipped). Logs in runs/eval/logs/geneval-<shard>.log. EVAL_GPUS (default all 8).
#   bash grpo/t2i/eval/score_geneval.sh runs/eval/sft runs/eval/grpo-ipr ...
set -uo pipefail
cd "$(dirname "$0")/../../.."
[ $# -ge 1 ] || { echo "usage: $0 <eval OUT dir>..." >&2; exit 2; }
GPUS=${EVAL_GPUS:-0,1,2,3,4,5,6,7}
IFS=, read -ra G <<< "$GPUS"
for out in "$@"; do
  [ -f "$out/render-complete.json" ] || { echo "$out is not fully rendered yet (no render-complete.json)" >&2; exit 1; }
done
if nvidia-smi --id="$GPUS" --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 > 1500 {busy=1} END {exit !busy}'; then
  echo "one of GPUs $GPUS already has more than 1.5 GB in use; free them first" >&2; exit 1
fi
venvs/train/bin/python -m grpo.t2i.eval.score_geneval "$@" --dry-run || exit 1
LOGS=runs/eval/logs; mkdir -p "$LOGS"
echo "### GenEval2 $(date) gpus=$GPUS"
pids=()
for i in "${!G[@]}"; do
  CUDA_VISIBLE_DEVICES=${G[$i]} venvs/train/bin/python -m grpo.t2i.eval.score_geneval "$@" --shard "$i/${#G[@]}" >> "$LOGS/geneval-$i.log" 2>&1 &
  pids+=("$!")
done
# Background jobs of a script ignore Ctrl-C: stop them here, or the judges would keep their GPUs after the script exits
trap 'echo "### interrupted: stopping the judges" >&2; kill "${pids[@]}" 2>/dev/null; wait; exit 130' INT TERM
failed=0
for i in "${!pids[@]}"; do wait "${pids[$i]}" || { echo "### shard $i FAILED: see $LOGS/geneval-$i.log" >&2; failed=1; }; done
venvs/train/bin/python -m grpo.t2i.eval.score_geneval "$@" --dry-run | grep -v '^shard'
[ $failed = 0 ] && echo "### GENEVAL2 COMPLETE $(date)" || { echo "### some shards failed; rerun the same command to resume" >&2; exit 1; }
