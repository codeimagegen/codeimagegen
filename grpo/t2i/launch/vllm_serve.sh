#!/usr/bin/env bash
# The GRPO vLLM server, in the foreground: train.sh starts it next to the trainer, vllm_node.sh on the vLLM
# node of a 2-node run. One place for its flags, so the two can't drift (the sampler is part of the policy).
# Env, from the run config: GRPO_VLLM_DTYPE GRPO_SPEC_K GRPO_VLLM_MAX_SEQS GRPO_VLLM_UTIL GRPO_VLLM_MAX_MODEL_LEN GRPO_VLLM_PORT;
# from the caller: GRPO_TRAIN_ENV GRPO_MODEL GRPO_VLLM_GPUS, optional GRPO_VLLM_DP=1 (engines; TP = GPUs / DP) and
# GRPO_VLLM_BIND=127.0.0.1 (0.0.0.0 to serve another node).
# The caller sets the process environment (train.sh: CUDA_HOME, VLLM_WORKER_MULTIPROC_METHOD, TMPDIR, caches).
set -euo pipefail
ngpu=$(echo "$GRPO_VLLM_GPUS" | tr ',' '\n' | wc -l); dp=${GRPO_VLLM_DP:-1}
(( ngpu % dp == 0 )) || { echo "GRPO_VLLM_GPUS ($ngpu GPUs) do not split into GRPO_VLLM_DP=$dp engines" >&2; exit 2; }
spec=(); [ "${GRPO_SPEC_K:?}" -gt 0 ] && spec=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$GRPO_SPEC_K}")
CUDA_VISIBLE_DEVICES=$GRPO_VLLM_GPUS VLLM_SERVER_DEV_MODE=1 exec "$GRPO_TRAIN_ENV/bin/vllm" serve "$GRPO_MODEL" \
  --host "${GRPO_VLLM_BIND:-127.0.0.1}" --port "${GRPO_VLLM_PORT:?}" --tensor-parallel-size $(( ngpu / dp )) --data-parallel-size "$dp" \
  --disable-custom-all-reduce --gpu-memory-utilization "${GRPO_VLLM_UTIL:?}" --dtype "${GRPO_VLLM_DTYPE:?}" \
  --kv-cache-dtype auto --model-impl vllm --max-model-len "${GRPO_VLLM_MAX_MODEL_LEN:?}" --max-num-seqs "${GRPO_VLLM_MAX_SEQS:?}" \
  --attention-config '{"backend":"FLASH_ATTN"}' \
  --compilation-config '{"pass_config":{"fuse_allreduce_rms":false}}' "${spec[@]}" \
  --weight-transfer-config '{"backend":"nccl"}' --logprobs-mode processed_logprobs --max-logprobs -1
