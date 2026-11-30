#!/usr/bin/env bash
# The trainer node of a 2-node GRPO run: train.sh with the trainer on all 8 GPUs and vLLM on VLLM_NODE
# (started there first with vllm_node.sh). When it ends, however it ends, it tells the vLLM node to stop (GRPO_STOP_PORT).
#   GRPO_CONFIG=configs/grpo-ipr.env VLLM_NODE=<host> GRPO_MODEL=... GRPO_OUTPUT=runs/grpo-ipr GRPO_REPO=$PWD \
#     bash grpo/t2i/launch/trainer_node.sh
# The judge relay must be running for GRPO_OUTPUT/relay (grpo/t2i/launch/run_relay.sh).
set -uo pipefail
: "${VLLM_NODE:?set VLLM_NODE (the host running vllm_node.sh)}"
# The weight-sync group's address (vLLM's get_ip): this node's IP, not a guess
export VLLM_HOST_IP=${VLLM_HOST_IP:-$(hostname -i | awk '{print $1}')}
export GRPO_VLLM_HOST=$VLLM_NODE GRPO_VLLM_NGPU=${GRPO_VLLM_NGPU:-8} GRPO_VLLM_DP=${GRPO_VLLM_DP:-2} GRPO_TRAIN_GPUS=${GRPO_TRAIN_GPUS:-0,1,2,3,4,5,6,7}
REPO=$(cd "$(dirname "$0")/../../.." && pwd)
source "$REPO/configs/lib.sh"
load_config GRPO_CONFIG grpo   # for GRPO_STOP_PORT; train.sh loads it again (values already set win, so it is the same)
bash "$REPO/grpo/t2i/launch/train.sh" &
train_pid=$!
trap 'echo "[trainer-node] TERM: stopping training"; kill -TERM "$train_pid" 2>/dev/null || true' TERM INT
while :; do
  wait "$train_pid"; rc=$?
  kill -0 "$train_pid" 2>/dev/null || break   # wait also returns when a trap runs; keep waiting until it has exited
done
curl -fsS -m 10 "http://$VLLM_NODE:$GRPO_STOP_PORT/" >/dev/null 2>&1 || true   # the vLLM node: done
exit "$rc"
