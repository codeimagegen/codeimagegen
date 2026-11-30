#!/usr/bin/env bash
# The judge relay for a run, from the same run config as the trainer (GRPO_CONFIG, required): --judge GRPO_JUDGE,
# --max-calls GRPO_MAX_CALLS, --strip-comments / --remove-unused as GRPO_STRIP_COMMENTS and GRPO_REMOVE_UNUSED ask,
# --poll-ms 1000. The judge model, effort and output-token cap are GRPO_JUDGE_MODEL, GRPO_JUDGE_EFFORT and
# GRPO_JUDGE_MAX_OUTPUT_TOKENS (read by grpo/t2i/relay_code.mjs).
#   GRPO_CONFIG=configs/grpo-ipr.env GRPO_OUTPUT=runs/grpo-ipr bash grpo/t2i/launch/run_relay.sh   # own window
# REMOTE (default $GRPO_OUTPUT/relay): the run's relay directory, host:/path when the relay runs elsewhere (rsync).
# The evidence (every request and answer) goes to LOCAL (default $GRPO_OUTPUT-relay-log). Needs OPENAI_API_KEY (.env).
# GRPO_DRY_RUN=1 prints the relay command and exits.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../../.." && pwd); cd "$REPO"
source configs/lib.sh
load_config GRPO_CONFIG grpo
: "${GRPO_OUTPUT:?set GRPO_OUTPUT}"
source "$REPO/grpo/t2i/launch/check_judge.sh"
require_settings GRPO_JUDGE GRPO_STRIP_COMMENTS GRPO_REMOVE_UNUSED GRPO_MAX_CALLS GRPO_JUDGE_MODEL GRPO_JUDGE_EFFORT GRPO_JUDGE_MAX_OUTPUT_TOKENS
args=(--judge "$GRPO_JUDGE" --remote "${REMOTE:-$GRPO_OUTPUT/relay}" --local "${LOCAL:-$GRPO_OUTPUT-relay-log}" --poll-ms "${POLL_MS:-1000}"
  --max-calls "$GRPO_MAX_CALLS")
[[ $GRPO_STRIP_COMMENTS == 1 ]] && args+=(--strip-comments)
[[ $GRPO_REMOVE_UNUSED == 1 ]] && args+=(--remove-unused)
echo "[relay] judge $GRPO_JUDGE_MODEL ($GRPO_JUDGE_EFFORT effort, max $GRPO_JUDGE_MAX_OUTPUT_TOKENS output tokens): node grpo/t2i/relay.mjs ${args[*]}"
[[ ${GRPO_DRY_RUN:-0} == 1 ]] && exit 0
[[ -z ${REMOTE:-} ]] && mkdir -p "$GRPO_OUTPUT/relay"
mkdir -p "${LOCAL:-$GRPO_OUTPUT-relay-log}"
if [[ -f .env ]]; then exec node --env-file=.env grpo/t2i/relay.mjs "${args[@]}"; fi
exec node grpo/t2i/relay.mjs "${args[@]}"
