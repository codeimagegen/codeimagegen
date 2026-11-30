#!/usr/bin/env bash
# T2I SFT on one 8-GPU node. The run settings come from a config, required:
#   SFT_CONFIG=configs/sft-qwen3.8-27b.env bash train/sft.sh          # the paper's run for that base (configs/README.md)
# Every setting the config sets (configs/sft-common.env; docs/RUNNING.md has the table) can be overridden on the command
# line. The resolved settings are printed and written to OUT/resolved-config.env.
# Machine settings: DATA_DIR (default data/sft/<SFT_DATA>, with train.jsonl from train/fetch_sft_data.py), BASE_DIR
# (default models/<SFT_BASE>, downloaded at the revision pinned in train/bases.py if absent), OUT (default
# runs/<SFT_NAME>), TRAIN_ENV (default venvs/train), WANDB_PROJECT (default cig).
# Checkpoints every SFT_SAVE_STEPS with a receipt; running the same command again resumes from the newest complete one.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd); cd "$REPO"
source configs/lib.sh
load_config SFT_CONFIG sft
require_settings "${SFT_SETTINGS[@]}"
T=${TRAIN_ENV:-$REPO/venvs/train}/bin
data_dir=${DATA_DIR:-data/sft/$SFT_DATA}; out=${OUT:-runs/$SFT_NAME}; bdir=${BASE_DIR:-models/$SFT_BASE}
mkdir -p "$out"
echo "[sft] settings ($SFT_CONFIG):"
show_settings "$out/resolved-config.env" "${SFT_SETTINGS[@]}"
test -f "$data_dir/train.jsonl" || { echo "no $data_dir/train.jsonl: train/fetch_sft_data.py $SFT_DATA --out $data_dir" >&2; exit 2; }
"$T/python" train/fetch_sft_data.py "$SFT_DATA" --out "$data_dir" --staged
read -r repo rev needs_fla < <(PYTHONPATH=train "$T/python" -c "import bases; b=bases.get('$SFT_BASE'); print(b['repo'], b['revision'], int(b['fla']))")
# The same kernel check as the GRPO launcher: fla 0.6.0 is the gated-delta-rule kernel we checked; without fla the
# linear-attention layers take the ~3.5x slower PyTorch path, and other versions are untested
if (( needs_fla )); then "$T/python" -c "
from importlib.metadata import version, PackageNotFoundError
try: v = version('flash-linear-attention')
except PackageNotFoundError: v = None
assert v == '0.6.0', f'need flash-linear-attention 0.6.0, have {v}'"; fi
test -f "$bdir/config.json" || HF_HUB_OFFLINE=0 "$T/hf" download "$repo" --revision "$rev" --local-dir "$bdir" >/dev/null
export PYTHONPATH=$REPO:$REPO/train PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
cuda_env "${T%/bin}"   # nvcc on PATH: fla's fp16 path JIT-compiles a TileLang kernel with it on the first update
export WANDB_NAME=$SFT_NAME WANDB_RUN_ID=$SFT_NAME WANDB_RESUME=allow WANDB_DIR=$out WANDB_PROJECT=${WANDB_PROJECT:-cig}
[[ -n ${WANDB_API_KEY:-} ]] || export WANDB_MODE=${WANDB_MODE:-offline}
# FSDP2 settings; the wrap class comes from train/bases.py (train_lora.py passes it to the trainer's fsdp_config)
export ACCELERATE_USE_FSDP=true FSDP_CPU_RAM_EFFICIENT_LOADING=true FSDP_ACTIVATION_CHECKPOINTING=true
export FSDP_AUTO_WRAP_POLICY=TRANSFORMER_BASED_WRAP
export FSDP_USE_ORIG_PARAMS=true FSDP_SYNC_MODULE_STATES=true FSDP_SHARDING_STRATEGY=FULL_SHARD
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,garbage_collection_threshold:0.8
args=(--data "$data_dir/train.jsonl" --output "$out" --model "$bdir"
  --base "$SFT_BASE" --max-len "$SFT_MAX_LEN" --max-steps "$SFT_MAX_STEPS" --stop-step "$SFT_STOP_STEP"
  --batch-size "$SFT_BATCH_SIZE" --grad-accum "$SFT_GRAD_ACCUM" --lr "$SFT_LR" --warmup-steps "$SFT_WARMUP_STEPS"
  --lora-r "$SFT_LORA_R" --precision "$SFT_PRECISION" --sampling "$SFT_SAMPLING"
  --save-steps "$SFT_SAVE_STEPS" --loss-chunk "$SFT_LOSS_CHUNK" --checkpoint-receipts --resume --lora-alpha "$SFT_LORA_ALPHA")
[[ $SFT_VAL == 1 ]] && args+=(--val-data "$data_dir/validation.jsonl" --eval-steps "$SFT_EVAL_STEPS")
# liger's RMSNorm/SwiGLU kernels when installed (they are not in envs/)
"$T/python" -c 'import liger_kernel' 2>/dev/null && args+=(--liger) || echo "[sft] liger_kernel not installed: running without --liger"
nvidia-smi --query-gpu=index,name,memory.used --format=csv,noheader
echo "[sft] ${args[*]}"
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 exec "$T/python" -m torch.distributed.run --standalone --nproc_per_node="$SFT_NPROC" train/train_lora.py "${args[@]}"
