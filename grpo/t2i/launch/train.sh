#!/bin/bash
# T2I GRPO: the trainer, the vLLM server and the reward service on one node, or the trainer node of a 2-node run
# (grpo/t2i/launch/trainer_node.sh sets GRPO_VLLM_HOST). The run settings come from a config, required:
#   GRPO_CONFIG=configs/grpo-ipr.env GRPO_TRAIN_GPUS=0,1,2,3 GRPO_VLLM_GPUS=4,5,6,7 GRPO_MODEL=... GRPO_OUTPUT=... \
#     bash grpo/t2i/launch/train.sh
# The judge relay (grpo/t2i/launch/run_relay.sh, same GRPO_CONFIG) must be running for GRPO_OUTPUT/relay.
# Every setting the config sets (configs/grpo-common.env; docs/RUNNING.md has the table) can be overridden on the command
# line; the resolved settings are printed and written to GRPO_OUTPUT/resolved-config.env. GRPO_DRY_RUN=1 prints them
# and the service and trainer command lines, then exits.
# Machine settings (not in a config): GRPO_MODEL GRPO_OUTPUT (required); GRPO_REPO (default: this checkout);
#   GRPO_TRAIN_GPUS (0,1) GRPO_VLLM_GPUS (2,3) GRPO_VLLM_HOST GRPO_VLLM_NGPU GRPO_VLLM_DP (1) GRPO_TRAIN_ENV (venvs/train)
#   GRPO_EVAL_ENV (venvs/eval) GRPO_TRITON_CACHE GRPO_RENDER_ENV GRPO_RUN_NAME GRPO_PROMPTS GRPO_WANDB_PROJECT
#   GRPO_WANDB_ENTITY GRPO_WANDB_MODE GRPO_STALL_S GRPO_STALL_GRACE_S (both relay timeout + 600) GRPO_MIN_FREE_GB (10)
#   GRPO_SPACE_WAIT_S (7200).
# Resume: run the same command again. GRPO_AMEND_RESUME=<reason> resumes with changed source files (grpo/amendment.py).
# Smoke test: GRPO_STEPS=6 GRPO_RESUME_TEST_AT=5 GRPO_REPORT_TO=none (stops after checkpoint 5, restarts and resumes).
# Under Slurm: sbatch --gres=gpu:8 --export=ALL,GRPO_CONFIG=...,GRPO_REPO=$PWD,... grpo/t2i/launch/train.sh
set -euo pipefail
: "${GRPO_REPO:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
source "$GRPO_REPO/configs/lib.sh"
load_config GRPO_CONFIG grpo
source "$GRPO_REPO/grpo/t2i/launch/check_judge.sh"
require_settings "${GRPO_SETTINGS[@]}"
if [ "$GRPO_JUDGE" = image ] && [ "$GRPO_STRIP_COMMENTS" = 1 ]; then
  echo "GRPO_STRIP_COMMENTS=1 is for the judges that read the program (code, imagecode, combined), not $GRPO_JUDGE" >&2; exit 1; fi
if [ "$GRPO_REMOVE_UNUSED" = 1 ] && [ "$GRPO_STRIP_COMMENTS" != 1 ]; then
  echo "GRPO_REMOVE_UNUSED=1 needs GRPO_STRIP_COMMENTS=1" >&2; exit 1; fi
export GRPO_STARTED=$(date +%s)
GRPO_TRAIN_GPUS=${GRPO_TRAIN_GPUS:-0,1}; GRPO_VLLM_GPUS=${GRPO_VLLM_GPUS:-2,3}
GRPO_TRAIN_NPROC=$(echo "$GRPO_TRAIN_GPUS" | tr ',' '\n' | wc -l | tr -d ' ')
GRPO_VLLM_DP=${GRPO_VLLM_DP:-1}
if [ -n "${GRPO_VLLM_HOST:-}" ]; then GRPO_VLLM_GPUS=; GRPO_VLLM_NGPU=${GRPO_VLLM_NGPU:?set GRPO_VLLM_NGPU with GRPO_VLLM_HOST}
else GRPO_VLLM_NGPU=$(echo "$GRPO_VLLM_GPUS" | tr ',' '\n' | wc -l | tr -d ' '); fi
# Recorded in the resume fingerprint: the TP size as before, plus the engine count when there are several
GRPO_VLLM_TP=$(( GRPO_VLLM_NGPU / GRPO_VLLM_DP )); [ "$GRPO_VLLM_DP" = 1 ] || GRPO_VLLM_TP="$GRPO_VLLM_TP x $GRPO_VLLM_DP engines"
export GRPO_MODEL GRPO_VLLM_DTYPE GRPO_VLLM_TP   # the trainer records them (with GRPO_SPEC_K) in its resume fingerprint
: "${GRPO_MODEL:?set GRPO_MODEL}" "${GRPO_OUTPUT:?set GRPO_OUTPUT}"
# PROMPT_SET=<name> picks a prompt file from grpo/t2i/prompt_sets.tsv; GRPO_PROMPTS=<path> overrides it
GRPO_PROMPTS=${GRPO_PROMPTS:-$(bash "$GRPO_REPO/grpo/t2i/launch/prompt_set.sh" "$GRPO_REPO" "$PROMPT_SET")}
GRPO_RUN_NAME=${GRPO_RUN_NAME:-$(basename "$GRPO_OUTPUT")}   # stable across resumes of the same run directory
GRPO_TRAIN_ENV=${GRPO_TRAIN_ENV:-$GRPO_REPO/venvs/train}
GRPO_EVAL_ENV=${GRPO_EVAL_ENV:-$GRPO_REPO/venvs/eval}
GRPO_JUDGE_ARGS=(--judge "$GRPO_JUDGE")
if [ "$GRPO_STRIP_COMMENTS" = 1 ]; then GRPO_JUDGE_ARGS+=(--strip-comments); fi
if [ "$GRPO_REMOVE_UNUSED" = 1 ]; then GRPO_JUDGE_ARGS+=(--remove-unused); fi
REWARD_ARGS=(--model "$GRPO_MODEL" "${GRPO_JUDGE_ARGS[@]}" --output "$GRPO_OUTPUT" --group-size "$GRPO_GROUP_SIZE"
  --groups-per-update "$GRPO_GROUPS" --relay-timeout-s "$GRPO_RELAY_TIMEOUT_S" --max-completion "$GRPO_MAX_COMPLETION"
  --port "$GRPO_REWARD_PORT")
TRAIN_ARGS=(--model "$GRPO_MODEL" --output "$GRPO_OUTPUT" --steps "$GRPO_STEPS" --prompts "$GRPO_PROMPTS"
  --reward-url "http://127.0.0.1:$GRPO_REWARD_PORT" --vllm-port "$GRPO_VLLM_PORT"
  --group-size "$GRPO_GROUP_SIZE" --groups-per-update "$GRPO_GROUPS" --lr "$GRPO_LR" --lr-scheduler "$GRPO_LR_SCHEDULER"
  --save-steps "$GRPO_SAVE_STEPS" --keep-every "$GRPO_KEEP_EVERY" --report-to "$GRPO_REPORT_TO" --run-name "$GRPO_RUN_NAME"
  --precision "$GRPO_PRECISION" --fp16-init-scale "$GRPO_FP16_INIT_SCALE" --kl "$GRPO_KL" --max-grad-norm "$GRPO_MAX_GRAD_NORM"
  --stop-failed-rate "$GRPO_STOP_FAILED_RATE" --stop-patience "$GRPO_STOP_PATIENCE" --lora-r "$GRPO_LORA_R"
  --lora-alpha "$GRPO_LORA_ALPHA" --seed "$GRPO_SEED" --max-completion "$GRPO_MAX_COMPLETION"
  --render-concurrency "$GRPO_RENDER_CONCURRENCY" --render-timeout-ms "$GRPO_RENDER_TIMEOUT_MS"
  ${GRPO_AMEND_RESUME:+--amend-resume "$GRPO_AMEND_RESUME"})
if [ "${GRPO_DRY_RUN:-0}" = 1 ]; then
  echo "### settings ($GRPO_CONFIG)"; show_settings "" "${GRPO_SETTINGS[@]}"
  echo "### reward server: ${REWARD_ARGS[*]}"; echo "### trainer: ${TRAIN_ARGS[*]}"; exit 0
fi
mkdir -p "$GRPO_OUTPUT"
echo "### settings ($GRPO_CONFIG)"
show_settings "$GRPO_OUTPUT/resolved-config.env" "${GRPO_SETTINGS[@]}"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader
if nvidia-smi --id="$GRPO_TRAIN_GPUS${GRPO_VLLM_GPUS:+,$GRPO_VLLM_GPUS}" --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 > 1500 {bad=1} END{exit !bad}'; then
  echo "ERROR: GPU memory already in use before start (stale process on $(hostname)); not starting" >&2; exit 1
fi
echo "### $(hostname) $(date) steps=$GRPO_STEPS groups=$GRPO_GROUPS x $GRPO_GROUP_SIZE lr=$GRPO_LR lr_scheduler=$GRPO_LR_SCHEDULER lora_r=$GRPO_LORA_R kl=$GRPO_KL max_grad_norm=$GRPO_MAX_GRAD_NORM resume_test_at=${GRPO_RESUME_TEST_AT:-none} out=$GRPO_OUTPUT"
test -f "$GRPO_MODEL/config.json" && test -f "$GRPO_MODEL/SHA256SUMS" && test -f "$GRPO_PROMPTS"
# A policy from prepare_policy.sh records its merge dtype in SOURCE.json: it must be the trainer's (docs/RUNNING.md
# "Trainer precision"; fp32 takes either). A policy without SOURCE.json is not checked.
if [ -f "$GRPO_MODEL/SOURCE.json" ] && [ "$GRPO_PRECISION" != fp32 ]; then
  want=$([ "$GRPO_PRECISION" = fp16 ] && echo float16 || echo bfloat16)
  have=$("$GRPO_EVAL_ENV/bin/python" -c "import json,sys; print(json.load(open(sys.argv[1])).get('dtype'))" "$GRPO_MODEL/SOURCE.json" 2>/dev/null || echo unknown)
  [ "$have" = "$want" ] || { echo "GRPO_PRECISION=$GRPO_PRECISION needs a $want policy; $GRPO_MODEL was merged in $have (SOURCE.json)" >&2; exit 2; }
fi
if [ -n "${GRPO_RESUME_TEST_AT:-}" ] && [ -n "${GRPO_VLLM_HOST:-}" ]; then echo "GRPO_RESUME_TEST_AT restarts vLLM: not with GRPO_VLLM_HOST"; exit 1; fi
if [ -n "${GRPO_RESUME_TEST_AT:-}" ] && [ $(( GRPO_RESUME_TEST_AT % GRPO_SAVE_STEPS )) != 0 ]; then echo "GRPO_RESUME_TEST_AT must be a multiple of GRPO_SAVE_STEPS"; exit 1; fi

export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
R_ENV=${GRPO_RENDER_ENV:-}; [ -n "$R_ENV" ] && [ -f "$R_ENV" ] && source "$R_ENV"   # optional: a script that puts node + Chrome libs on PATH
# HF's default cache under the real home, kept after HOME moves below
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface} HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
# npm ci put puppeteer's Chrome under the real home: keep finding it after HOME moves below
export PUPPETEER_CACHE_DIR=${PUPPETEER_CACHE_DIR:-$HOME/.cache/puppeteer}
test -d "$PUPPETEER_CACHE_DIR/chrome-headless-shell" || test -d "$PUPPETEER_CACHE_DIR/chrome" || { echo "no puppeteer Chrome in $PUPPETEER_CACHE_DIR (run npm ci, or set PUPPETEER_CACHE_DIR)"; exit 1; }
export NETRC=${NETRC:-$HOME/.netrc}   # `wandb login` credentials, which also live under the real home
export HOME=$GRPO_OUTPUT/home TMPDIR=/tmp/t2i-${SLURM_JOB_ID:-manual}   # vLLM's Unix sockets need a short TMPDIR path
export XDG_CACHE_HOME=$GRPO_OUTPUT/cache XDG_CONFIG_HOME=$GRPO_OUTPUT/config XDG_DATA_HOME=$GRPO_OUTPUT/data XDG_RUNTIME_DIR=$GRPO_OUTPUT/runtime
export VLLM_CACHE_ROOT=$GRPO_OUTPUT/vllm-cache
# GRPO_TRITON_CACHE: a warmed Triton cache (same model and stack) skips the first-use autotuning of every gated-delta shape
export TRITON_CACHE_DIR=${GRPO_TRITON_CACHE:-$XDG_CACHE_HOME/triton}
unset FLASHINFER_WORKSPACE_BASE
mkdir -p "$HOME" "$TMPDIR" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" "$XDG_RUNTIME_DIR" "$VLLM_CACHE_ROOT" "$TRITON_CACHE_DIR"
export PYTHONPATH="$GRPO_REPO:$GRPO_REPO/train${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1
GRPO_GPU_TAG=$(nvidia-smi --id="${GRPO_TRAIN_GPUS%%,*}" --query-gpu=name --format=csv,noheader | awk '{print tolower($NF)}')
# The W&B key: WANDB_API_KEY, else the WANDB_API_KEY line of .env, else NETRC. Only the value is read (the line may carry a
# comment); it is never printed.
if [ "$GRPO_REPORT_TO" = wandb ] && [ -z "${WANDB_API_KEY:-}" ] && [ -f "$GRPO_REPO/.env" ]; then
  WANDB_API_KEY=$(sed -n "s/^WANDB_API_KEY=[\"']\{0,1\}\([A-Za-z0-9_]*\).*/\1/p" "$GRPO_REPO/.env" | head -1)
  if [ -n "$WANDB_API_KEY" ]; then export WANDB_API_KEY; else unset WANDB_API_KEY; fi
fi
# Without a W&B login the run logs offline (as SFT does; `wandb sync $GRPO_OUTPUT/wandb/...` uploads it later)
if [ -z "${GRPO_WANDB_MODE:-}" ] && [ "$GRPO_REPORT_TO" = wandb ] && [ -z "${WANDB_API_KEY:-}" ] && ! grep -qs api.wandb.ai "$NETRC"; then
  echo "### no W&B login (WANDB_API_KEY, .env or wandb login): logging offline to $GRPO_OUTPUT/wandb" >&2
  GRPO_WANDB_MODE=offline
fi
export WANDB_MODE=${GRPO_WANDB_MODE:-online} WANDB_DIR=$GRPO_OUTPUT/wandb WANDB_PROJECT=${GRPO_WANDB_PROJECT:-cig} \
  WANDB_RUN_ID=$GRPO_RUN_NAME WANDB_RESUME=allow \
  WANDB_TAGS="$GRPO_PRECISION,vllm-$GRPO_VLLM_DTYPE,mtp$GRPO_SPEC_K,${GRPO_TRAIN_NPROC}x-trainer,$GRPO_GPU_TAG"
if [ -n "${GRPO_WANDB_ENTITY:-}" ]; then export WANDB_ENTITY=$GRPO_WANDB_ENTITY; fi   # unset: the W&B account's default entity
mkdir -p "$WANDB_DIR"
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_FLASHINFER_SAMPLER=0
export ACCELERATE_USE_FSDP=true FSDP_CPU_RAM_EFFICIENT_LOADING=true FSDP_ACTIVATION_CHECKPOINTING=true
# The decoder layer FSDP wraps, for the policy's model family (train/bases.py; Qwen3_5DecoderLayer for every Qwen run)
GRPO_BASE_LAYER=$("$GRPO_TRAIN_ENV/bin/python" -c "import sys; sys.path.insert(0, '$GRPO_REPO/train'); import bases; print(bases.for_model_dir('$GRPO_MODEL')['layer'])") || exit 1
export FSDP_AUTO_WRAP_POLICY=TRANSFORMER_BASED_WRAP FSDP_TRANSFORMER_CLS_TO_WRAP=$GRPO_BASE_LAYER
export FSDP_USE_ORIG_PARAMS=true FSDP_SYNC_MODULE_STATES=true FSDP_SHARDING_STRATEGY=FULL_SHARD FSDP_OFFLOAD_PARAMS=$GRPO_OFFLOAD_PARAMS
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,garbage_collection_threshold:0.8
cuda_env "$GRPO_TRAIN_ENV"
cd "$GRPO_REPO"

echo "### fail-fast checks"
"$GRPO_TRAIN_ENV/bin/python" - <<'PY'
import inspect, os, torch
from vllm.distributed.weight_transfer import packed_tensor
from trl import GRPOTrainer
assert torch.cuda.device_count() >= 4, f"need 4 GPUs, saw {torch.cuda.device_count()}"
assert packed_tensor.DEFAULT_PACKED_BUFFER_SIZE_BYTES <= 256 * 1024 * 1024, "weight-sync buffer patch missing"
assert 'if self.temperature != 1.0:' in inspect.getsource(GRPOTrainer), "TRL temperature patch missing"
import grpo.t2i.trainer, grpo.t2i.reward_server  # import errors fail here, not after the model load
# fla 0.6.0 is the gated-delta-rule kernel we checked (docs/RUNNING.md "Trainer precision"); others are untested
from importlib.metadata import version
import sys; sys.path.insert(0, os.path.join(os.environ['GRPO_REPO'], 'train')); import bases
if bases.for_model_dir(os.environ['GRPO_MODEL'])['fla']:   # Qwen3.5's gated-delta-rule layers; Gemma has none
    assert version('flash-linear-attention') == '0.6.0', f"need flash-linear-attention 0.6.0, have {version('flash-linear-attention')}"
elif int(os.environ['GRPO_SPEC_K']) > 0:
    raise SystemExit("GRPO_SPEC_K > 0 needs an MTP head; this model family has none (train/bases.py): set GRPO_SPEC_K=0")
assert os.environ['GRPO_PRECISION'] in ('bf16', 'fp16', 'fp32'), "GRPO_PRECISION must be bf16, fp16 or fp32"
if int(os.environ['GRPO_SPEC_K']) > 0:
    import json
    from vllm.config.speculative import SpeculativeConfig
    assert 'qwen3_5_text' in inspect.getsource(SpeculativeConfig.hf_config_override), "vLLM MTP patch missing (envs/setup_envs.sh)"
    weights = json.load(open(os.path.join(os.environ['GRPO_MODEL'], 'model.safetensors.index.json')))['weight_map']
    assert any(k.startswith('mtp.') for k in weights), "GRPO_SPEC_K > 0 needs MTP weights in GRPO_MODEL (python -m grpo.t2i.add_mtp)"
print('training stack ok:', torch.cuda.get_device_name(0), 'x', torch.cuda.device_count())
PY
"$GRPO_EVAL_ENV/bin/python" -m unittest grpo.t2i.tests.test_reward_code grpo.t2i.tests.test_reward_server grpo.t2i.tests.test_rendering grpo.t2i.tests.test_resume
test -d "$GRPO_REPO/node_modules" || { echo "run npm ci in $GRPO_REPO first (renderer needs puppeteer)"; exit 1; }

GRPO_REWARD_PID= GRPO_VLLM_PID= GRPO_TRAIN_PID=
kill_tree() {   # kill_tree SIGNAL PID: the process and everything it started (vLLM's workers hold the GPUs, not its server)
  local c; for c in $(pgrep -P "$2" 2>/dev/null); do kill_tree "$1" "$c"; done; kill -"$1" "$2" 2>/dev/null || true
}
# TERM, up to 60 s to exit, then KILL whatever is left (with its children), and reap. One TERM and an immediate exit left a
# server stuck in a weight sync holding its GPUs after a failed run, outside Slurm.
stop_services() {
  local p alive i pids=()
  for p in "$GRPO_TRAIN_PID" "$GRPO_REWARD_PID" "$GRPO_VLLM_PID"; do [ -n "$p" ] && pids+=("$p"); done
  [ ${#pids[@]} -gt 0 ] || return 0
  kill "${pids[@]}" 2>/dev/null || true
  for i in $(seq 1 12); do
    alive=0; for p in "${pids[@]}"; do kill -0 "$p" 2>/dev/null && alive=1; done
    [ $alive = 0 ] && break; sleep 5
  done
  for p in "${pids[@]}"; do kill -0 "$p" 2>/dev/null && kill_tree 9 "$p"; done
  wait "${pids[@]}" 2>/dev/null || true
}
finish() {
  GRPO_RC=$?; trap - EXIT TERM INT
  stop_services
  export GRPO_RC GRPO_JOB_ID=${SLURM_JOB_ID:-manual}
  "$GRPO_EVAL_ENV/bin/python" - <<'PY' || true
import os, time
from pathlib import Path
from grpo.state import atomic_json
atomic_json(Path(os.environ['GRPO_OUTPUT']) / 'lifecycle' / (os.environ['GRPO_JOB_ID'] + '-end.json'), dict(event='end', job_id=os.environ['GRPO_JOB_ID'],
    exit_code=int(os.environ['GRPO_RC']), elapsed_s=time.time() - int(os.environ['GRPO_STARTED'])))
PY
  exit "$GRPO_RC"
}
trap finish EXIT; trap 'exit 143' TERM; trap 'exit 130' INT

CUDA_VISIBLE_DEVICES= "$GRPO_EVAL_ENV/bin/python" -u -m grpo.t2i.reward_server "${REWARD_ARGS[@]}" \
  > "$GRPO_OUTPUT/reward-${SLURM_JOB_ID:-manual}.log" 2>&1 &
GRPO_REWARD_PID=$!
start_vllm() {
  [ -z "${GRPO_VLLM_HOST:-}" ] || return 0   # on another node
  GRPO_TRAIN_ENV=$GRPO_TRAIN_ENV GRPO_MODEL=$GRPO_MODEL GRPO_VLLM_GPUS=$GRPO_VLLM_GPUS GRPO_VLLM_DP=$GRPO_VLLM_DP \
    bash "$GRPO_REPO/grpo/t2i/launch/vllm_serve.sh" >> "$GRPO_OUTPUT/vllm-${SLURM_JOB_ID:-manual}.log" 2>&1 &
  GRPO_VLLM_PID=$!
}
wait_ready() {
  local i
  for i in $(seq 1 540); do   # 90 min: a cold read of the 54GB model from a shared disk has taken 13 min
    kill -0 "$GRPO_REWARD_PID" && { [ -n "${GRPO_VLLM_HOST:-}" ] || kill -0 "$GRPO_VLLM_PID"; } || { echo "a service died during startup"; tail -n 20 "$GRPO_OUTPUT"/reward-*.log "$GRPO_OUTPUT"/vllm-*.log; exit 1; }
    if curl -fsS "http://127.0.0.1:$GRPO_REWARD_PORT" >/dev/null 2>&1 && curl -fsS "http://${GRPO_VLLM_HOST:-127.0.0.1}:$GRPO_VLLM_PORT/health" >/dev/null 2>&1; then return 0; fi
    sleep 10
  done
  echo 'services failed readiness' >&2; exit 1
}
start_vllm
wait_ready
echo "### services ready $(date)"

# One trainer phase. STOP_AT: kill the trainer once checkpoint-STOP_AT is committed.
phase() {
  local STOP_AT=$1
  CUDA_VISIBLE_DEVICES=$GRPO_TRAIN_GPUS "$GRPO_TRAIN_ENV/bin/torchrun" --nproc_per_node="$GRPO_TRAIN_NPROC" -m grpo.t2i.trainer "${TRAIN_ARGS[@]}" &
  GRPO_TRAIN_PID=$!
  (
    t0=$(date +%s); relay=${GRPO_RELAY_TIMEOUT_S:-3600}
    # Both above the relay timeout, so a stuck judge step fails with "Relay results missing", not the watchdog.
    STALL=${GRPO_STALL_S:-$((relay + 600))}; GRACE=${GRPO_STALL_GRACE_S:-$((relay + 600))}
    while kill -0 "$GRPO_TRAIN_PID" 2>/dev/null; do
      sleep 60; now=$(date +%s)
      # `|| true`: before the first update there is no file, and under set -e a failing stat would end this loop
      last=$(stat -c %Y "$GRPO_OUTPUT"/timing/update-*.json 2>/dev/null | sort -n | tail -1 || true)
      # No update yet in this phase (fresh start: no file; resume: only older ones): startup gets GRACE. `${last:-$t0}`
      # made a fresh start's last equal t0, so it was held to STALL.
      limit=$STALL; if [ -z "$last" ] || [ "$last" -lt "$t0" ]; then last=$t0; limit=$GRACE; fi
      if [ -n "$STOP_AT" ] && [ -f "$GRPO_OUTPUT/checkpoint-$STOP_AT/run-complete.json" ]; then echo "### checkpoint-$STOP_AT committed; stopping trainer for the resume test"; touch "$GRPO_OUTPUT/.stopped-at-$STOP_AT"; kill "$GRPO_TRAIN_PID"; break; fi
      if [ $((now - last)) -gt "$limit" ]; then echo "### WATCHDOG: no training progress for $((now - last))s"; kill "$GRPO_TRAIN_PID"; break; fi
    done
  ) &
  if wait "$GRPO_TRAIN_PID"; then return 0; fi
  [ -n "$STOP_AT" ] && [ -f "$GRPO_OUTPUT/.stopped-at-$STOP_AT" ] && { echo "### TRAIN STOPPED AT $STOP_AT"; sleep 30; return 0; }
  return 1
}
phase "${GRPO_RESUME_TEST_AT:-}"
if [ -n "${GRPO_RESUME_TEST_AT:-}" ]; then
  # Restart vLLM too, as a real restart would: the stop can land mid weight sync, which leaves vLLM's workers waiting
  # on the killed trainer forever.
  echo "### resume test: restarting vLLM and the trainer from checkpoint-$GRPO_RESUME_TEST_AT"
  kill "$GRPO_VLLM_PID" 2>/dev/null || true
  for i in $(seq 1 12); do kill -0 "$GRPO_VLLM_PID" 2>/dev/null || break; sleep 5; done   # a stuck server may ignore TERM
  kill -9 "$GRPO_VLLM_PID" 2>/dev/null || true; wait "$GRPO_VLLM_PID" 2>/dev/null || true
  for i in $(seq 1 60); do   # its GPUs must be free before the new server sizes its KV cache
    nvidia-smi --id="$GRPO_VLLM_GPUS" --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 > 1500 {busy=1} END{exit !busy}' || break
    sleep 5
  done
  start_vllm
  wait_ready
  echo "### services ready again $(date)"
  phase ""
fi
echo "TRAIN COMPLETE"
