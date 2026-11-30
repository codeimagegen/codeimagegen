# Helpers the launchers source (train/sft.sh, grpo/t2i/launch/*.sh). Not a config.
# The run settings each launcher needs, all set by a config (configs/sft-*.env, configs/grpo-*.env). A launcher refuses
# to start when one is unset, so the code's own defaults never apply silently. docs/RUNNING.md lists them.
CONFIG_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SFT_SETTINGS=(SFT_NAME SFT_BASE SFT_DATA SFT_PRECISION SFT_LORA_R SFT_LORA_ALPHA SFT_LR SFT_WARMUP_STEPS SFT_MAX_STEPS
  SFT_STOP_STEP SFT_SAVE_STEPS SFT_MAX_LEN SFT_SAMPLING SFT_VAL SFT_EVAL_STEPS SFT_BATCH_SIZE SFT_GRAD_ACCUM SFT_LOSS_CHUNK
  SFT_NPROC)
GRPO_SETTINGS=(GRPO_JUDGE GRPO_STRIP_COMMENTS GRPO_REMOVE_UNUSED GRPO_JUDGE_MODEL GRPO_JUDGE_EFFORT
  GRPO_JUDGE_MAX_OUTPUT_TOKENS GRPO_MAX_CALLS GRPO_RELAY_TIMEOUT_S GRPO_STEPS GRPO_GROUPS GRPO_GROUP_SIZE GRPO_LR
  GRPO_LR_SCHEDULER GRPO_KL GRPO_MAX_GRAD_NORM GRPO_LORA_R GRPO_LORA_ALPHA GRPO_SEED GRPO_PRECISION GRPO_FP16_INIT_SCALE
  GRPO_MAX_COMPLETION GRPO_OFFLOAD_PARAMS GRPO_STOP_FAILED_RATE GRPO_STOP_PATIENCE GRPO_SAVE_STEPS GRPO_KEEP_EVERY
  GRPO_REPORT_TO PROMPT_SET GRPO_RENDER_CONCURRENCY GRPO_RENDER_TIMEOUT_MS GRPO_VLLM_DTYPE GRPO_SPEC_K GRPO_VLLM_MAX_SEQS
  GRPO_VLLM_UTIL GRPO_VLLM_MAX_MODEL_LEN GRPO_VLLM_PORT GRPO_REWARD_PORT GRPO_STOP_PORT)

# load_config VAR STAGE: source the config file named by $VAR (STAGE: sft or grpo); refuse without one.
load_config() {
  local file=${!1:-}
  if [ -z "$file" ] || [ ! -f "$file" ]; then
    echo "set $1 to a run config${file:+ ($file does not exist)}: $(cd "$CONFIG_DIR" && ls "$2"-*.env | grep -v common | sed 's#^#configs/#' | xargs)" >&2
    exit 1
  fi
  source "$file"
}

# require_settings NAME...: refuse to start if any is unset or empty.
require_settings() {
  local n missing=()
  for n in "$@"; do [ -n "${!n:-}" ] || missing+=("$n"); done
  [ ${#missing[@]} = 0 ] || { echo "unset run settings (the config must set them): ${missing[*]}" >&2; exit 1; }
}

# show_settings FILE NAME...: print NAME=value for each, and write the same lines to FILE (none: print only).
show_settings() {
  local file=$1 n; shift
  for n in "$@"; do printf '%s=%q\n' "$n" "${!n:-}"; done | if [ -n "$file" ]; then tee "$file"; else cat; fi
}

# cuda_env VENV: nvcc and the CUDA libraries of the venv's nvidia wheels on PATH (fla's fp16 path and FlashInfer JIT-compile
# kernels with it).
cuda_env() {
  export CUDA_HOME="$1/lib/python3.12/site-packages/nvidia/cu13"; export PATH="$1/bin:$CUDA_HOME/bin:$PATH"
}
