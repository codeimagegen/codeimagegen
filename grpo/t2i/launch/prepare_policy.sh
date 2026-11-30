#!/usr/bin/env bash
# Build a GRPO starting policy from a base model and an SFT adapter: merge on CPU (~60 GB RAM for the 27B), rekey (Qwen),
# SHA256SUMS, MTP head (Qwen), SOURCE.json. train.sh refuses a policy whose SOURCE.json dtype is not its GRPO_PRECISION's.
#   bash grpo/t2i/launch/prepare_policy.sh ADAPTER [bfloat16|float16] [OUT]
# ADAPTER: a local SFT checkpoint directory (adapter_model.safetensors + adapter_config.json), or, with SFT_REPO=<hf-org>/<repo>,
#   its path inside that HF repo (e.g. checkpoints/checkpoint-2200).
# OUT (default runs/policies/policy-<step>[-fp16][-<base>][-mtp]): refuses to overwrite. Paper runs: float16 (fp16 trainer).
# BASE (qwen3.8-27b; qwen3.5-9b, gemma-4-31b: train/bases.py) picks the base model, downloaded at its pinned revision to
# models/<base> unless BASE_DIR points at a copy. Gemma 4 needs neither rekey nor MTP (run it with GRPO_SPEC_K=0).
# Env: TRAIN_ENV (default venvs/train).
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../../.." && pwd); cd "$REPO"
ck=${1:?usage: prepare_policy.sh ADAPTER [bfloat16|float16] [OUT]}; dtype=${2:-bfloat16}
[[ $dtype == bfloat16 || $dtype == float16 ]] || { echo "dtype must be bfloat16 or float16, got $dtype" >&2; exit 2; }
T=${TRAIN_ENV:-$REPO/venvs/train}/bin
base=${BASE:-qwen3.8-27b}
read -r base_repo base_rev mtp rekey < <(PYTHONPATH=train "$T/python" -c "import bases; b=bases.get('$base'); print(b['repo'], b['revision'], int(b['mtp']), int(b['rekey']))")
step=${ck%/}; step=${step##*-}; fp16=; if [[ $dtype == float16 ]]; then fp16=-fp16; fi
suffix=; [[ $base == qwen3.8-27b ]] || suffix=-$base; if ((mtp)); then suffix=$suffix-mtp; fi
out=${3:-runs/policies/policy-$step$fp16$suffix}
[[ ! -e $out ]] || { echo "$out already exists; not overwriting" >&2; exit 2; }
w=$out.tmp; rm -rf "$w"; mkdir -p "$w"
export HF_HUB_OFFLINE=0 PYTHONPATH=$REPO:$REPO/train
bdir=${BASE_DIR:-models/$base}
[[ -n ${BASE_DIR:-} ]] || "$T/hf" download "$base_repo" --revision "$base_rev" --local-dir "$bdir" >/dev/null
if [[ -n ${SFT_REPO:-} ]]; then
  # list the two files (hf download --include takes one pattern only)
  "$T/hf" download "$SFT_REPO" "$ck/adapter_model.safetensors" "$ck/adapter_config.json" --local-dir "$w/sft" >/dev/null
  adapter=$w/sft/$ck; source=$SFT_REPO/$ck
else
  adapter=$ck; source=$(cd "$ck" && pwd)
fi
test -s "$adapter/adapter_model.safetensors" || { echo "no adapter_model.safetensors in $adapter" >&2; exit 2; }
echo "[prep] $source ($dtype) on $base -> $out"
"$T/python" train/merge_adapter.py --adapter "$adapter" --base "$bdir" --out "$w/merged-raw" --dtype "$dtype"
if ((rekey)); then "$T/python" -m grpo.t2i.rekey_merged --src "$w/merged-raw" --out "$w/policy"; rm -rf "$w/merged-raw"
else mv "$w/merged-raw" "$w/policy"; fi
(cd "$w/policy" && sha256sum *.safetensors > SHA256SUMS)
if ((mtp)); then "$T/python" -m grpo.t2i.add_mtp --src "$w/policy" --base "$bdir" --out "$w/final"; else mv "$w/policy" "$w/final"; fi
printf '{"base": "%s", "base_repo": "%s", "base_revision": "%s", "sft_repo": "%s", "checkpoint": "%s", "dtype": "%s", "built": "%s", "image_git": "%s"}\n' \
  "$base" "$base_repo" "$base_rev" "${SFT_REPO:-local}" "$ck" "$dtype" "$(date -u +%FT%TZ)" "$(git rev-parse --short HEAD 2>/dev/null || echo '?')" > "$w/final/SOURCE.json"
mv "$w/final" "$out"; rm -rf "$w"
echo "[prep] done: $out"; cat "$out/SHA256SUMS"
