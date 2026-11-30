#!/bin/bash
# All CPU tests. Run from the repo root after envs/setup_envs.sh and npm install.
#   PY=venvs/eval/bin/python TPY=venvs/train/bin/python bash docs/run_tests.sh
# PY: the reward-side venv (numpy, PIL). TPY: the training venv (torch, transformers, peft, trl, accelerate).
set -uo pipefail
PY=${PY:-venvs/eval/bin/python}; TPY=${TPY:-venvs/train/bin/python}
export PYTHONPATH="$PWD:$PWD/train${PYTHONPATH:+:$PYTHONPATH}" CUDA_VISIBLE_DEVICES=
fail=0; run() { echo "== $*"; "$@" || fail=1; }
# reward side, imports, launchers and run configs
run "$PY" -m unittest grpo.t2i.tests.test_disk_space grpo.t2i.tests.test_post grpo.t2i.tests.test_resume \
  grpo.t2i.tests.test_rendering grpo.t2i.tests.test_reward_code grpo.t2i.tests.test_reward_look \
  grpo.t2i.tests.test_reward_server grpo.t2i.tests.test_cases_sets grpo.t2i.tests.test_prompt_set \
  grpo.t2i.tests.test_judge_names grpo.t2i.tests.test_system_prompt grpo.t2i.tests.test_fetch_base grpo.t2i.tests.test_generate_one \
  grpo.tests.amendment_test grpo.tests.exec_failures_test grpo.tests.rendering_isolation_test grpo.tests.strip_fence_test \
  grpo.tests.test_blank grpo.tests.imports_test grpo.tests.docs_test grpo.t2i.tests.test_configs grpo.t2i.tests.test_launch_judge
run "$PY" -m unittest train/fetch_sft_data_test.py
# benchmarks (DPG-Bench, WISE): the WISE tests are skipped until bash bench/fetch.sh wise has run
run "$PY" -m unittest bench/build_cases_test.py bench/flag_test.py bench/cells_test.py bench/dpg_score_test.py bench/wise_score_test.py
# trainer side (torch and friends)
run "$TPY" -m unittest grpo.t2i.tests.test_rekey_merged grpo.t2i.tests.test_add_mtp grpo.t2i.tests.test_importance_sampling \
  grpo.t2i.tests.test_padding grpo.t2i.tests.test_eval_merge grpo.t2i.tests.test_eval_summary grpo.t2i.tests.test_epoch_resume \
  grpo.t2i.tests.test_weight_sync
run "$TPY" -m grpo.tests.distributed_test --backend gloo
run "$TPY" train/bases.py
for t in train/train_lora_resume_test.py train/sft_callback_test.py train/sft_checkpoint_test.py train/sft_sampler_test.py \
  train/sft_sampling_trainer_test.py train/sft_stop_step_trainer_test.py train/sft_fp16_test.py train/sft_loss_test.py \
  train/sft_activation_offload_test.py train/bases_lora_test.py train/sft_fsdp2_fixups_test.py; do run "$TPY" "$t"; done
# JavaScript: renderer, judge relays and payloads, PRISM-Bench scoring
run node --test renderer/render_baseline.test.mjs renderer/render_worker.test.mjs grpo/tests/renderer_worker.test.mjs grpo/t2i/tests/*.test.mjs
[ $fail = 0 ] && echo "ALL TESTS PASSED" || { echo "SOME TESTS FAILED"; exit 1; }
