#!/usr/bin/env bash
# The vLLM node of a 2-node GRPO run (the paper's layout: 2 x 8 GPUs). This node serves vLLM on all its GPUs as two TP-4
# engines (40 s per 8 x 8 batch, against 46 s for one TP-8 engine and 51 s for one TP-4); the other node runs
# trainer_node.sh, whose trainer uses all 8 of its GPUs and reaches this server on GRPO_VLLM_PORT (weights over NCCL).
# Start this first, with the same GRPO_MODEL and GRPO_CONFIG (required) as the trainer node.
#   GRPO_CONFIG=configs/grpo-ipr.env GRPO_MODEL=runs/policies/policy-2200-fp16-mtp bash grpo/t2i/launch/vllm_node.sh
# It stops when the trainer node calls GRPO_STOP_PORT (trainer_node.sh does on exit, however it ends), or, with
# TRAINER_HOST set, once that host has stopped resolving for 10 min after it resolved once (the trainer node is gone).
# Machine env: GRPO_MODEL (required), GRPO_TRAIN_ENV (venvs/train), GRPO_VLLM_GPUS (0-7), GRPO_VLLM_DP (2), GRPO_TRITON_CACHE,
#      WORK (scratch directory, default /tmp/grpo-vllm-node). The vLLM settings come from the config (vllm_serve.sh).
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../../.." && pwd); cd "$REPO"
source configs/lib.sh
load_config GRPO_CONFIG grpo
require_settings GRPO_PRECISION GRPO_VLLM_DTYPE GRPO_SPEC_K GRPO_VLLM_MAX_SEQS GRPO_VLLM_UTIL GRPO_VLLM_MAX_MODEL_LEN GRPO_VLLM_PORT GRPO_STOP_PORT
: "${GRPO_MODEL:?set GRPO_MODEL}"
work=${WORK:-/tmp/grpo-vllm-node}; home=$work/home; rm -f "$work/stop"
# The weight-sync group's address (vLLM's get_ip, which the trainer sends here): this node's IP, not a guess
export VLLM_HOST_IP=${VLLM_HOST_IP:-$(hostname -i | awk '{print $1}')}
export GRPO_TRAIN_ENV=${GRPO_TRAIN_ENV:-$REPO/venvs/train} GRPO_MODEL
export GRPO_VLLM_GPUS=${GRPO_VLLM_GPUS:-0,1,2,3,4,5,6,7} GRPO_VLLM_DP=${GRPO_VLLM_DP:-2} GRPO_VLLM_BIND=0.0.0.0
# The environment train.sh gives its own vLLM server
export HOME=$home TMPDIR=/tmp/grpo XDG_CACHE_HOME=$home/cache XDG_CONFIG_HOME=$home/config XDG_DATA_HOME=$home/data \
  XDG_RUNTIME_DIR=$home/runtime VLLM_CACHE_ROOT=$home/vllm-cache TRITON_CACHE_DIR=${GRPO_TRITON_CACHE:-$home/cache/triton} HF_HUB_OFFLINE=1 \
  VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_FLASHINFER_SAMPLER=0 PYTHONUNBUFFERED=1 LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-} \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,garbage_collection_threshold:0.8 PYTHONPATH=$REPO:$REPO/train
cuda_env "$GRPO_TRAIN_ENV"
unset FLASHINFER_WORKSPACE_BASE
mkdir -p "$HOME" "$TMPDIR" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" "$XDG_RUNTIME_DIR" "$VLLM_CACHE_ROOT" "$TRITON_CACHE_DIR"
echo "[vllm-node] $(hostname) ($VLLM_HOST_IP): $GRPO_MODEL, $GRPO_VLLM_DTYPE, $GRPO_VLLM_DP engines on GPUs $GRPO_VLLM_GPUS"
bash grpo/t2i/launch/vllm_serve.sh &
vllm_pid=$!
stop_vllm() {
  kill "$vllm_pid" 2>/dev/null || true
  for _ in $(seq 12); do kill -0 "$vllm_pid" 2>/dev/null || break; sleep 5; done
  pkill -9 -f "$GRPO_TRAIN_ENV/bin/vllm serve|VLLM::" 2>/dev/null || true
}
trap 'echo "[vllm-node] TERM: stopping vLLM"; stop_vllm; exit 143' TERM INT
# The trainer node calls GRPO_STOP_PORT when it is done: then this node is done too
STOP_FILE=$work/stop "$GRPO_TRAIN_ENV/bin/python" -c '
import http.server, os, pathlib
class Stop(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        pathlib.Path(os.environ["STOP_FILE"]).touch(); self.send_response(200); self.end_headers()
    def log_message(self, *a): pass
http.server.HTTPServer(("0.0.0.0", int(os.environ["GRPO_STOP_PORT"])), Stop).handle_request()' &
seen=0 gone=0   # the trainer node counts as gone only after it has resolved once
while kill -0 "$vllm_pid" 2>/dev/null; do
  [[ -f $work/stop ]] && { echo "[vllm-node] the trainer node is done: stopping vLLM"; stop_vllm; exit 0; }
  if [[ -n ${TRAINER_HOST:-} ]]; then
    if getent hosts "$TRAINER_HOST" >/dev/null; then seen=1 gone=0; elif (( seen )); then gone=$((gone + 1)); fi
    (( gone < 60 )) || { echo "[vllm-node] $TRAINER_HOST gone for 10 min: stopping vLLM"; stop_vllm; exit 0; }
  fi
  sleep 10
done
wait "$vllm_pid" && rc=0 || rc=$?
echo "[vllm-node] vLLM exited ($rc) before the trainer node was done" >&2; exit 1
