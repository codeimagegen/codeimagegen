#!/bin/bash
# Build the two Python environments, pinned to the versions the paper's runs used, and apply the training env's patches.
#   bash envs/setup_envs.sh [prefix]           (default prefix: ./venvs)   python3.12 -m venv + pip
#   USE_UV=1 bash envs/setup_envs.sh [prefix]  the same envs built with uv (finds or downloads Python 3.12; faster)
# Use uv also when python3.12 itself comes from uv: `python3.12 -m venv` on uv's ~/.local/bin copy makes venvs that
# cannot find the stdlib ("No module named 'encodings'"). To rebuild with uv, delete the venvs first.
# train env (SFT, GRPO trainer, vLLM server): envs/grpo-venv.txt plus envs/patches.py.
# eval env (GRPO reward service, renderer gate, tests): envs/eval-venv.txt.
# SKIP_NPM=1: venvs only (e.g. a container image that already has node_modules).
set -euo pipefail
cd "$(dirname "$0")/.."      # always run from the repo root
command -v node >/dev/null && command -v npm >/dev/null || { echo "need node 22+ and npm on PATH"; exit 1; }
command -v nvidia-smi >/dev/null || echo "warning: no nvidia-smi; training needs NVIDIA GPUs"
P=${1:-./venvs}; mkdir -p "$P"
make_env() {   # make_env NAME REQUIREMENTS
  if [ "${USE_UV:-0}" = 1 ]; then
    # --seed keeps pip inside the venv. Copy, don't hardlink, from uv's cache: the patches rewrite installed files.
    UV_LINK_MODE=copy uv venv --seed --python 3.12 "$P/$1" && UV_LINK_MODE=copy uv pip install --python "$P/$1/bin/python" -r "$2"
  else
    python3.12 -m venv "$P/$1" && "$P/$1/bin/pip" install -U pip && "$P/$1/bin/pip" install -r "$2"
  fi
}
if [ "${USE_UV:-0}" = 1 ]; then command -v uv >/dev/null || { echo "need uv on PATH (https://docs.astral.sh/uv/)"; exit 1; }
else command -v python3.12 >/dev/null || { echo "need python3.12 on PATH (or USE_UV=1)"; exit 1; }; fi
# vLLM and Triton compile against Python.h. With uv, check the 3.12 it would use (a fresh uv download has headers).
if [ "${USE_UV:-0}" = 1 ]; then PY=$(uv python find 3.12 2>/dev/null || true); else PY=python3.12; fi
if [ -n "$PY" ] && ! "$PY" -c "import os, sysconfig, sys; sys.exit(not os.path.exists(os.path.join(sysconfig.get_paths()['include'], 'Python.h')))"; then
  echo "$PY has no Python.h; install the headers (python3.12-dev on Ubuntu) or use USE_UV=1"; exit 1
fi
make_env train envs/grpo-venv.txt
make_env eval envs/eval-venv.txt
"$P/train/bin/python" envs/patches.py
# puppeteer (headless Chrome renderer) for the reward and benchmarks; openai, acorn and terser for the judge relay
[ "${SKIP_NPM:-0}" = 1 ] || npm ci
echo "done: $P/train $P/eval"
