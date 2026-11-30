#!/bin/bash
# Print the prompt file for a PROMPT_SET name: prompt_set.sh REPO NAME (sets are listed in grpo/t2i/prompt_sets.tsv)
set -euo pipefail
repo=$1; name=$2; reg=$repo/grpo/t2i/prompt_sets.tsv
rel=$(awk -F'\t' -v n="$name" '$1==n {print $2}' "$reg")
[ -n "$rel" ] || { echo "unknown PROMPT_SET '$name'; known: $(grep -v '^#' "$reg" | cut -f1 | xargs)" >&2; exit 1; }
[ -f "$repo/$rel" ] || { echo "PROMPT_SET '$name': missing $repo/$rel" >&2; exit 1; }
echo "$repo/$rel"
