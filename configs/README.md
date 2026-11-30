# Run configs

The settings of the paper's runs. The launchers need one: `SFT_CONFIG=<file>` for `train/sft.sh`, `GRPO_CONFIG=<file>`
for the GRPO launchers. Each run setting is set in one place: `sft-common.env` and `grpo-common.env` hold the shared
values, the other files only what differs (the base, or the reward). A config only sets variables that are not already
set, so anything on the command line wins. The launchers print the resolved settings and write them to
`<output>/resolved-config.env`. A value with no recorded run config is marked `# not recorded:`. `lib.sh` holds the
launchers' helpers and the list of settings each launcher requires. docs/RUNNING.md section 8 lists every setting.

| file | run |
|---|---|
| `sft-common.env`, `grpo-common.env` | the shared settings (sourced by the files below) |
| `sft-qwen3.8-27b.env` | SFT of the main model (`train/sft.sh`) |
| `sft-qwen3.5-9b.env`, `sft-gemma-4-31b.env` | SFT of the other two bases |
| `grpo-ir.env` | GRPO with IR (image only, `GRPO_JUDGE=image`) |
| `grpo-pr.env` | GRPO with PR (program only, `GRPO_JUDGE=code`) |
| `grpo-ipr.env` | GRPO with IPR (program and image in one call, `GRPO_JUDGE=imagecode`) |
| `grpo-avgr.env` | GRPO with avgR (mean of the PR and IR calls, `GRPO_JUDGE=combined`) |
| `grpo-<variant>.env` | the supplementary reward variants |

A GRPO run used two 8-GPU nodes:

    SFT_CONFIG=configs/sft-qwen3.8-27b.env bash train/sft.sh
    bash grpo/t2i/launch/prepare_policy.sh runs/sft-qwen3.8-27b/checkpoint-2200 float16 runs/policies/sft-fp16-mtp
    # node B:
    GRPO_CONFIG=configs/grpo-ipr.env GRPO_MODEL=$PWD/runs/policies/sft-fp16-mtp bash grpo/t2i/launch/vllm_node.sh
    # node A, two windows:
    GRPO_CONFIG=configs/grpo-ipr.env GRPO_OUTPUT=$PWD/runs/grpo-ipr bash grpo/t2i/launch/run_relay.sh
    GRPO_CONFIG=configs/grpo-ipr.env VLLM_NODE=<node B> GRPO_MODEL=$PWD/runs/policies/sft-fp16-mtp \
      GRPO_OUTPUT=$PWD/runs/grpo-ipr GRPO_REPO=$PWD bash grpo/t2i/launch/trainer_node.sh

On one node, run `grpo/t2i/launch/train.sh` with the same `GRPO_CONFIG` instead of the last two scripts (set
`GRPO_TRAIN_GPUS`, `GRPO_VLLM_GPUS`).
