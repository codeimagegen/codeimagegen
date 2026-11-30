#!/usr/bin/env bash
# Fetch what the benchmark scorers need, at the commits the paper used, and check the files the code pins.
#   bash bench/fetch.sh [geneval2] [wise] [dpg]       # no argument: all three
#   NO_WEIGHTS=1 bash bench/fetch.sh                  # code only, no judge weights
# geneval2  facebookresearch/GenEval2 @ a6e82d2 -> third_party/GenEval2; evaluation.py copied to runs/geneval2/ (its
#           sha256 must be protocol.json's scorer_sha256); Qwen/Qwen3-VL-8B-Instruct @ 0c351dd -> runs/geneval2/ (venvs/train hf)
# wise      PKU-YuanGroup/WISE @ 09b5539 -> third_party/WISE (WISE_legacy is used). The judge is the OpenAI API.
# dpg       TencentQQGYLab/ELLA @ 3c228f1, dpg_bench/ only -> third_party/ELLA; mPLUG-large VQA from ModelScope
#           (damo/mplug_visual-question-answering_coco_large_en, branch master: ModelScope has no pinned revision for
#           it) -> runs/dpg/modelscope with venvs/dpg (envs/dpg-venv.txt). Prints the DPG_MPLUG_DIR to export.
# Then: python bench/build_cases.py (the DPG and WISE case files, checked against data/eval/SHA256SUMS).
set -euo pipefail
cd "$(dirname "$0")/.."
want=("$@"); [ ${#want[@]} -gt 0 ] || want=(geneval2 wise dpg)

sha256() { if command -v sha256sum >/dev/null; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi; }
check() {  # check FILE SHA256
  local have; have=$(sha256 "$1")
  [ "$have" = "$2" ] || { echo "FAIL: $1 has sha256 $have, expected $2" >&2; exit 1; }
  echo "ok  $1"
}
clone() {  # clone URL COMMIT DIR [sparse path]: a shallow checkout of one commit; an existing DIR must be at COMMIT
  local url=$1 commit=$2 dir=$3 sparse=${4:-}
  if [ -d "$dir/.git" ]; then
    [ "$(git -C "$dir" rev-parse HEAD)" = "$commit" ] || { echo "FAIL: $dir is not at $commit; move it aside" >&2; exit 1; }
    echo "have $dir @ ${commit:0:7}"; return
  fi
  [ ! -e "$dir" ] || { echo "FAIL: $dir exists but is not a git checkout; move it aside" >&2; exit 1; }
  git init -q "$dir"
  git -C "$dir" remote add origin "$url"
  if [ -n "$sparse" ]; then git -C "$dir" sparse-checkout set "$sparse"; fi
  git -C "$dir" fetch -q --depth 1 --filter=blob:none origin "$commit"
  git -C "$dir" checkout -q FETCH_HEAD
  echo "got  $dir @ ${commit:0:7}"
}

for b in "${want[@]}"; do
  case $b in
  geneval2)
    clone https://github.com/facebookresearch/GenEval2.git a6e82d2289e8d418f27f0adee77908b07060eea3 third_party/GenEval2
    mkdir -p runs/geneval2
    cp third_party/GenEval2/evaluation.py runs/geneval2/evaluation.py
    check runs/geneval2/evaluation.py 90791e35321a1a2bf65366517dd60f39037f90435490eb122c0027b52d42cda9
    if [ -z "${NO_WEIGHTS:-}" ]; then
      venvs/train/bin/hf download Qwen/Qwen3-VL-8B-Instruct --revision 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b \
        --local-dir runs/geneval2/Qwen3-VL-8B-Instruct >/dev/null
      echo "got  runs/geneval2/Qwen3-VL-8B-Instruct"
    fi ;;
  wise)
    clone https://github.com/PKU-YuanGroup/WISE.git 09b5539d64681bf11102fc5c87e63a387beaf71d third_party/WISE
    W=third_party/WISE/WISE_legacy
    check $W/data/cultural_common_sense.json 7a59216c768698280cea37caa574b52f3faf054d73b398b9bb6b3161baf8e3aa
    check $W/data/spatio-temporal_reasoning.json e27d797885ad86e64d857d0cc93d33e04be572a8dcae95692a2c7e7876233f9a
    check $W/data/natural_science.json b262fae58e413c7a4bd3c3d5a089f8c6529feac227e4b6606be261a949035544
    check $W/gpt_eval.py 06fd6dcd7cf45a638fe8a3634b880d936077f161f3641002e58d7bf51daa2407
    check $W/Calculate.py 6302f116867d3d35c1a0d6a0366963c974cd40107bffa790b1270fc1efa3ccd5 ;;
  dpg)
    [ -x venvs/dpg/bin/python ] || { echo "dpg needs venvs/dpg (docs/RUNNING.md section 1)"; exit 1; }
    clone https://github.com/TencentQQGYLab/ELLA.git 3c228f1dc6c4d3cad0a47493816151a419f14db3 third_party/ELLA dpg_bench
    check third_party/ELLA/dpg_bench/dpg_bench.csv 68f507652a49aaa4f103f17bbf25e2322a9a318dc61380e6534b749fbf9317aa
    check third_party/ELLA/dpg_bench/compute_dpg_bench.py 0b2aa9977974e6df26efe93eef056f39aa9e1e3a517126ed329745e7ff37e03d
    if [ -z "${NO_WEIGHTS:-}" ]; then
      dir=$(PYTHONPATH=bench/dpg_stub venvs/dpg/bin/python -c "
from modelscope import snapshot_download
print(snapshot_download('damo/mplug_visual-question-answering_coco_large_en', cache_dir='runs/dpg/modelscope'))")
      echo "got  $dir"
      echo "export DPG_MPLUG_DIR=$dir"
    fi ;;
  *) echo "unknown benchmark $b (geneval2, wise, dpg)" >&2; exit 2 ;;
  esac
done
