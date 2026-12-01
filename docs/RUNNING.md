# Running SFT, GRPO and the evaluation

Run every command from the repository root. `configs/` holds the settings of the paper's runs, and every launcher
needs one: `SFT_CONFIG=<file>` for SFT, `GRPO_CONFIG=<file>` for GRPO. A config only sets variables that are not
already set, so anything on the command line wins. Each launcher prints the resolved settings and writes them to
`<output>/resolved-config.env`. Section 8 lists every setting.

## 1. Setup

What you need:

- Linux (x86_64 or aarch64) with NVIDIA GPUs (80 GB for the 27B model) and a driver for CUDA 13 (`nvidia-smi` shows
  "CUDA Version: 13.x"). The pinned environments use CUDA wheels, so setup and the tests need Linux; macOS is not
  supported.
- Python 3.12 with its headers (`python3.12-dev` on Ubuntu; vLLM compiles against them), or [uv](https://docs.astral.sh/uv/) (run the setup with `USE_UV=1` then).
- Node 22 or newer.
- GCC 11 or newer (`g++ --version`). fla's fp16 path compiles a TileLang kernel with nvcc, which uses `$CXX`, then
  `$CC`, then `g++`. On older systems load a newer gcc module or set `CXX`.
- About 250 GB of disk and 64 GB of RAM (the merge runs on the CPU).
- An OpenAI API key and a Hugging Face token.

Environments:

    bash envs/setup_envs.sh        # or: USE_UV=1 bash envs/setup_envs.sh
    cp .env.example .env           # fill in OPENAI_API_KEY (and WANDB_API_KEY if used)
    venvs/train/bin/hf auth login

`setup_envs.sh` makes `venvs/train` (SFT, GRPO trainer, vLLM; `envs/grpo-venv.txt`) and `venvs/eval` (reward service,
renderer gate, tests; `envs/eval-venv.txt`), applies three small patches to vLLM and TRL (`envs/patches.py`), and runs `npm ci`
(the pinned `package-lock.json`; puppeteer downloads its own Chrome). It ends with `done: ./venvs/train ./venvs/eval`. To rebuild with uv, delete
`venvs/` first.

DPG-Bench scoring needs a third environment (only for that step):

    python3.12 -m venv venvs/dpg && venvs/dpg/bin/pip install -r envs/dpg-venv.txt
    # or with uv:
    uv venv --python 3.12 venvs/dpg && VIRTUAL_ENV=venvs/dpg uv pip install -r envs/dpg-venv.txt

These pins are not the paper run's freeze, which was not kept. They install with uv and the ModelScope VQA pipeline
modules import; the mPLUG model has not been loaded or run with them.

Benchmarks:

    bash bench/fetch.sh            # GenEval2, WISE, ELLA (DPG-Bench) at pinned commits, plus the judge weights
    venvs/eval/bin/python bench/build_cases.py    # data/eval/{dpg,wise}-{cases.jsonl,manifest.json}, checked by sha256

`NO_WEIGHTS=1 bash bench/fetch.sh` fetches code only. The DPG part prints a `DPG_MPLUG_DIR=...` line; export it before
scoring DPG-Bench.

Check the install:

    PY=venvs/eval/bin/python TPY=venvs/train/bin/python bash docs/run_tests.sh

It ends with `ALL TESTS PASSED`. If the renderer tests fail with "Failed to launch the browser", Chrome is missing
system libraries. On Ubuntu:
`sudo apt-get install -y libatk1.0-0 libatk-bridge2.0-0 libcups2 libxkbcommon0 libxcomposite1 libxdamage1 libxrandr2 libgbm1 libpango-1.0-0 libasound2`

## 2. SFT

Fetch and check the data (needs access to the dataset repo):

    venvs/eval/bin/python train/fetch_sft_data.py geneval-flux --repo <hf-org>/<sft-dataset> --out data/sft/geneval-flux

Train (one node, 8 GPUs, 8 x batch 1 x accumulation 4 = 32 sequences per update):

    SFT_CONFIG=configs/sft-qwen3.8-27b.env bash train/sft.sh

The paper's run: LoRA r 64, alpha 32, LR 1.4e-4 with 30 warm-up updates and a linear decay to 0 at 2,400 updates,
stopped at 2,200, bf16, 8,192 tokens. The base model is downloaded at the revision pinned in `train/bases.py`.
Checkpoints go to `runs/sft-qwen3.8-27b/checkpoint-N` every 200 updates, each with a `CHECKPOINT_COMPLETE.json` receipt
(file hashes, data hash, world size). Running the same command again resumes from the newest complete checkpoint; it
refuses a checkpoint written on a different number of GPUs.

Other bases: `configs/sft-qwen3.5-9b.env` and `configs/sft-gemma-4-31b.env` (Gemma uses 9,216 tokens; its tokenizer
makes 340 examples longer than 8,192).

## 3. GRPO starting policy

    bash grpo/t2i/launch/prepare_policy.sh runs/sft-qwen3.8-27b/checkpoint-2200 float16 runs/policies/sft-fp16-mtp

This merges the adapter into the base model on the CPU in fp16 (the paper's trainer runs in fp16), renames the
weights so vLLM can load them, writes `SHA256SUMS` and `SOURCE.json`, and adds the base model's MTP head for
speculative decoding. With `SFT_REPO=<hf-org>/<sft-adapter-repo>`, the first argument is the checkpoint's path in that
repo (e.g. `checkpoints/checkpoint-2200`) and the adapter is downloaded. `BASE=qwen3.5-9b` or `BASE=gemma-4-31b` picks
another base; Gemma has no MTP head.

The trainer refuses a policy whose `SOURCE.json` dtype does not match `GRPO_PRECISION`.

## 4. GRPO

### Rewards

| paper name | judge input | `GRPO_JUDGE` | config | judge calls per program |
|---|---|---|---|---|
| IR | rendered image | `image` | `configs/grpo-ir.env` | 1 |
| PR | program | `code` | `configs/grpo-pr.env` | 1 |
| IPR | program and image | `imagecode` | `configs/grpo-ipr.env` | 1 |
| avgR | mean of the PR and IR calls | `combined` | `configs/grpo-avgr.env` | 2 |

All four use `gpt-6.1-sol` at medium reasoning effort (`grpo/t2i/relay_code.mjs`, `relay_image.mjs`). For the judges
that read the program, comments and unused code are removed first (`GRPO_STRIP_COMMENTS=1`, `GRPO_REMOVE_UNUSED=1`): a
comment claiming the program was checked raised scores. Programs that crash, time out or draw nothing get -1 and are
not sent to the judge. The supplementary variants (`configs/grpo-imagecode-look.env` and the others) use
`grpo/t2i/relay_look.mjs`.

The shared settings (`configs/grpo-common.env`): 250 updates of 8 prompts x 8 programs, LR 2e-5 decaying linearly to
0, KL 0.02, gradient clipping at 0.02, LoRA r 64 and alpha 32, fp16 trainer and vLLM, MTP with 4 draft tokens,
checkpoints every 5 updates with every 25th kept, the `ge2-prism` prompt set (1,000 GenEval2-style and 1,000
PRISM-style prompts, none in the SFT data).

### The judge relay

The trainer writes judge requests into `$GRPO_OUTPUT/relay`; the relay sends them to the API and writes the scores back.
Start it first, in its own window, with the same config, and leave it running:

    GRPO_CONFIG=configs/grpo-ipr.env GRPO_OUTPUT=$PWD/runs/grpo-ipr bash grpo/t2i/launch/run_relay.sh

It keeps every request and answer in `$GRPO_OUTPUT-relay-log`. `--max-calls` (30,000; 60,000 for avgR) caps the calls of
one relay process; past it the step fails and training stops. Run the relay from the same commit as the trainer: the
reward refuses scores from a different judge file. To relay from another machine, set `REMOTE=host:/path/to/relay`.
The relay machine must stay awake for the whole run; a sleeping laptop stalls training.

### Two nodes (the paper's layout)

Node B serves vLLM on its 8 GPUs as two TP-4 engines; node A trains on its 8 GPUs and sends weights over NCCL.

    # node B, first
    GRPO_CONFIG=configs/grpo-ipr.env GRPO_MODEL=$PWD/runs/policies/sft-fp16-mtp bash grpo/t2i/launch/vllm_node.sh
    # node A, after the relay is running
    GRPO_CONFIG=configs/grpo-ipr.env VLLM_NODE=<node B> GRPO_MODEL=$PWD/runs/policies/sft-fp16-mtp \
      GRPO_OUTPUT=$PWD/runs/grpo-ipr GRPO_REPO=$PWD bash grpo/t2i/launch/trainer_node.sh

When the trainer ends, however it ends, it tells node B to stop.

### One node

    GRPO_CONFIG=configs/grpo-ipr.env GRPO_TRAIN_GPUS=0,1,2,3 GRPO_VLLM_GPUS=4,5,6,7 \
      GRPO_MODEL=$PWD/runs/policies/sft-fp16-mtp GRPO_OUTPUT=$PWD/runs/grpo-ipr GRPO_REPO=$PWD \
      bash grpo/t2i/launch/train.sh

Under Slurm: `sbatch --gres=gpu:8 --export=ALL,GRPO_CONFIG=...,GRPO_REPO=$PWD,... grpo/t2i/launch/train.sh`. Before a real run, a smoke test with a stop and
resume: add `GRPO_STEPS=6 GRPO_RESUME_TEST_AT=5 GRPO_REPORT_TO=none` and a scratch `GRPO_OUTPUT`. It must end with
`TRAIN COMPLETE` and the log must show `### TRAIN STOPPED AT 5`.

### While it runs

- Checkpoints: `$GRPO_OUTPUT/checkpoint-N` (the newest three), and every 25th adapter in `$GRPO_OUTPUT/eval-adapters/`.
- Logs: the terminal, `$GRPO_OUTPUT/vllm-*.log`, `$GRPO_OUTPUT/reward-*.log`; per-phase times in
  `$GRPO_OUTPUT/timing/update-*.json`.
- W&B: with `GRPO_REPORT_TO=wandb` the run logs to project `cig` (`GRPO_WANDB_PROJECT`,
  `GRPO_WANDB_ENTITY`) under the name of `GRPO_OUTPUT`. One output directory is one W&B run. Without a W&B login it
  logs offline to `$GRPO_OUTPUT/wandb` (as SFT does); `wandb sync` uploads it later.
- `sampling/sampling_logp_difference/mean` is the gap between trainer and vLLM log-probs. With fp16 on both sides
  expect about 0.009.
- If it stops, run the same command again: it resumes from the newest checkpoint. If code changed in between, add
  `GRPO_AMEND_RESUME="<what changed>"`. A run cannot change judge, precision or LoRA settings on resume.

### Settings that matter

Every setting is in section 8. The ones that change the result: the reward (`GRPO_JUDGE`, `GRPO_STRIP_COMMENTS`,
`GRPO_REMOVE_UNUSED`, the judge model), the update size (`GRPO_GROUPS` x `GRPO_GROUP_SIZE`), the optimiser
(`GRPO_LR`, `GRPO_KL`, `GRPO_MAX_GRAD_NORM`, LoRA size), the precision (`GRPO_PRECISION`, see below) and the prompt
set. `GRPO_DRY_RUN=1` prints the resolved settings and the trainer and reward-server command lines without starting
anything.

### Trainer precision

The paper runs train in fp16 (`GRPO_PRECISION=fp16`) and sample in fp16 (`GRPO_VLLM_DTYPE=float16`). Measured on one
batch of real rollouts, as the cosine between each setting's LoRA gradient and the full-fp32 gradient:

| trainer | cos, layers 0-15 | cos, all layers | s per sequence at 2k / 4k / 8k tokens | GiB per GPU at 8k |
|---|---|---|---|---|
| bf16 + `fla` 0.6.0 | 0.53 | 0.84 | 1.1 / 1.9 / 3.8 | 51 |
| fp16 + `fla`, loss scale 1024 | 0.955 | 0.990 | 1.4 / 1.8 / 3.5 | 51 |
| fp32 + TF32 + `fla` | 0.976 | 0.994 | 2.0 / 3.6 / 7.4 | 102 |

bf16 rounding distorts the gradient of the early layers; losses do not show it. fp16 starts at loss scale 1024
(`--fp16-init-scale`; 65536 overflows on this model) and halves it on an overflow, which skips that update on every
rank; repeated `[fp16] step N: gradient overflow` lines mean fp16 does not suit the run. The policy must be merged in
the trainer's dtype (`prepare_policy.sh ... float16`); the launcher checks `SOURCE.json`. `flash-linear-attention`
0.6.0 is the version these numbers were measured with, and the launcher requires it for Qwen bases. Keep vLLM's dtype
matched to the trainer's: the gap between their log-probs is about 0.009 with fp16 on both sides and 0.014 with bf16.

Speed-ups that need no setting: the trainer computes the importance-sampling ratio from the training forward (no
extra forward pass), trims padding per micro-batch, and gathers only the LoRA weights to save a checkpoint. Tests in
`docs/run_tests.sh` check that loss and gradients are unchanged.

## 5. Evaluation

### Turn a GRPO checkpoint into a policy

The adapter is merged into the policy GRPO started from, not into the raw base model. That parent must be the merged
SFT policy without the MTP head:

    venvs/train/bin/python train/merge_adapter.py --adapter runs/sft-qwen3.8-27b/checkpoint-2200 \
      --base models/qwen3.8-27b --out runs/policies/sft-fp16-raw --dtype float16
    venvs/train/bin/python -m grpo.t2i.rekey_merged --src runs/policies/sft-fp16-raw --out runs/policies/sft-fp16
    (cd runs/policies/sft-fp16 && sha256sum *.safetensors > SHA256SUMS) && rm -rf runs/policies/sft-fp16-raw
    venvs/train/bin/python -m grpo.t2i.eval.merge_policy --adapter runs/grpo-ipr/checkpoint-250 \
      --parent runs/policies/sft-fp16 --base models/qwen3.8-27b --out runs/policies/grpo-ipr --dtype float16

`merge_policy` checks every merged weight against W + B A and writes `runs/policies/grpo-ipr` and
`runs/policies/grpo-ipr-mtp`.

### GenEval2 and PRISM-Bench

    EVAL_SETS=bench bash grpo/t2i/eval/run_inference.sh runs/policies/grpo-ipr-mtp runs/eval/grpo-ipr
    bash grpo/t2i/eval/score_geneval.sh runs/eval/grpo-ipr
    node --env-file=.env grpo/t2i/eval/score_prism.mjs runs/eval/grpo-ipr
    venvs/train/bin/python -m grpo.t2i.eval.summarize --policies grpo-ipr

`run_inference.sh` generates one program per case on 8 GPUs (one engine per GPU, MTP, the decoding of
`data/eval/protocol.json`: temperature 1, top-p 0.95, top-k 20, thinking off, 12,000 new tokens, a fixed seed per case)
and renders them as they finish. `EVAL_SETS=bench` is the 800 GenEval2 and 700 PRISM-Bench cases the paper reports;
the default (`bench,val-sft`) adds 382 validation cases, and `bench,val-ge2-prism` the validation set made for the
`ge2-prism` prompts. The paper's numbers use no validation set. All 1,882 default cases take 15-20 minutes on 8 H100. vLLM serves in bf16 (`EVAL_DTYPE`, default `bfloat16`), also the fp16-merged policies: that was the
script's default throughout the paper's evaluation, and `OUT/config.json` records the dtype of each run; `EVAL_DTYPE=float16`
serves in fp16. Base models without an MTP head need `EVAL_SPEC_K=0`
(`grpo.t2i.eval.fetch_base` downloads one). Rerunning resumes.

GenEval2 uses the official `evaluation.py` (GenEval2 a6e82d2; its sha256 is checked) with Qwen3-VL-8B-Instruct at
revision 0c351dd, one GPU per shard. PRISM-Bench uses gpt-4.1-2025-04-14 with the official rubrics
(`data/eval/prism-templates.json`). Code errors, timeouts and missing images score 0.

### DPG-Bench and WISE

These ran as one program per prompt (1,065 and 1,000 prompts), with the same decoding and seed rule, and were
rendered by `bench/renderer_libs`, the renderer the paper's DPG-Bench and WISE images came from. It lets programs load
scripts, stylesheets and fonts from any host; images, media and data requests are blocked. It is an older copy of
`renderer/`: it has no focus emulation, no two-frame wait before capture, and puts the program inline in the HTML instead
of inserting it through the DOM, so some programs that render with `renderer/` can come out blank or fail here.

    EVAL_SETS=dpg,wise EVAL_RENDER=0 bash grpo/t2i/eval/run_inference.sh runs/policies/grpo-ipr-mtp runs/eval-bench/grpo-ipr
    venvs/eval/bin/python bench/render.py runs/eval-bench/grpo-ipr grpo-ipr
    venvs/eval/bin/python bench/flag.py runs/bench/dpg/grpo-ipr/programs runs/bench/wise/grpo-ipr/programs \
      --out runs/bench/grpo-ipr-flagged.json
    PYTHONPATH=bench/dpg_stub venvs/dpg/bin/python bench/dpg_score.py runs/bench/dpg/grpo-ipr \
      --out runs/bench/dpg/grpo-ipr/dpg-mplug-large
    venvs/eval/bin/python bench/wise_score.py runs/bench/wise/grpo-ipr --out runs/bench/wise/grpo-ipr/wise-gpt-4o-2024-08-06 \
      --judge gpt-4o-2024-08-06 --workers 8
    venvs/eval/bin/python bench/cells.py --arm grpo-ipr --flags runs/bench/grpo-ipr-flagged.json

- `bench/flag.py` flags programs that fetch an image, live data, a data file, a 3D model or media instead of drawing.
  Flagged programs count as failures (score 0, not valid).
- DPG-Bench: the official ELLA scorer with mPLUG-large, one image per prompt (the paper protocol scores a 2x2 grid of
  four). One item (partiprompts97) cannot be scored by the official code, so the score is over 1,064 prompts.
- WISE: the original release (WISE_legacy), the official judge prompt, parser and WiScore. The official judge,
  gpt-4o-2024-05-13, has been shut down; we use gpt-4o-2024-08-06, so the numbers compare across our models only.
  Prompts where the judge refuses three times are dropped.
- `bench/cells.py` prints the table cells: score with failures and flagged programs at 0, and Valid = % of prompts
  with a rendered, non-blank, unflagged image.

## 6. API keys and costs

| key | used by | model |
|---|---|---|
| `OPENAI_API_KEY` | GRPO judge relay | gpt-6.1-sol, medium effort |
| `OPENAI_API_KEY` | PRISM-Bench scoring | gpt-4.1-2025-04-14 |
| `OPENAI_API_KEY` | WISE scoring | gpt-4o-2024-08-06 |
| `hf auth login` | released checkpoints and data | |
| `WANDB_API_KEY` | training curves (optional) | |

A GRPO run of 250 updates makes about 16,000 judge calls (32,000 for avgR). The relay's `--max-calls` cap stops a run
that would make more. WISE scoring costs about $3.5 per model; DPG-Bench and GenEval2 run on a local GPU.

## 7. Troubleshooting

- `Python.h: No such file or directory` from vLLM or Triton: Python 3.12 has no headers. Install `python3.12-dev`
  (Ubuntu) or use `USE_UV=1`.
- `vllm serve` dies at startup with "Ninja build failed": vLLM's all-reduce + RMSNorm fusion does not build with the
  pinned nvcc. The launchers turn it off; keep `--compilation-config '{"pass_config":{"fuse_allreduce_rms":false}}'` if
  you start vLLM yourself.
- `NCCL error: unhandled cuda error` at startup with TP > 1: if `NCCL_DEBUG=INFO` shows "Failed to bind NVLink SHARP
  (NVLS) Multicast memory", NVIDIA Fabric Manager is not running. Put `NCCL_NVLS_ENABLE=0` in front of the command;
  results do not change.
- The launcher refuses to start when a GPU already has more than 1.5 GB in use, when `flash-linear-attention` is not
  0.6.0, when `GRPO_SPEC_K` > 0 and the policy has no MTP weights, or when puppeteer's Chrome is missing.
- A resumed FSDP2 LoRA run used to restore only rank 0's share of the adapter. The trainer now loads
  `adapter_model.safetensors` on every rank and checks it; keep that if you change the resume code.
- The pinned nvcc (13.4) does not match torch's CUDA headers (13.0), so building CUDA extensions in `venvs/train`
  fails. Install `nvidia-cuda-nvcc==13.0.88 nvidia-nvvm==13.0.88 nvidia-cuda-crt==13.0.88` first if you need one.
- `namespace "std" has no member "conjunction"` when the trainer starts: nvcc is using an old host compiler (seen with
  gcc 8.5) to build fla's TileLang kernel. Load GCC 11 or newer, or set `CXX` to one (gcc 13 works).
- `train/train_lora.py` sets `HF_HUB_OFFLINE=1`. Set `HF_HUB_OFFLINE=0` for `--push-to-hub`.

## 8. All settings

Run settings come from the config files and are the same on every machine; machine settings have defaults in the
launchers. Any of them can be set on the command line. "common" is `configs/grpo-common.env` or
`configs/sft-common.env`; "arm" is the reward's own file (`configs/grpo-ir.env` and the others).

SFT (`train/sft.sh`):

| variable | paper value | set in | what it does |
|---|---|---|---|
| `SFT_NAME`, `SFT_BASE` | sft-qwen3.8-27b, qwen3.8-27b | `configs/sft-<base>.env` | run name (output `runs/<name>`), base model (`train/bases.py`) |
| `SFT_DATA` | geneval-flux | common | data set (`train/fetch_sft_data.py`) |
| `SFT_PRECISION` | bf16 | common | bf16 or fp16 |
| `SFT_LORA_R`, `SFT_LORA_ALPHA` | 64, 32 | common | LoRA size |
| `SFT_LR`, `SFT_WARMUP_STEPS` | 1.4e-4, 30 | common | learning rate, warm-up updates |
| `SFT_MAX_STEPS`, `SFT_STOP_STEP` | 2400, 2200 | common | end of the linear LR schedule; the update the run stops at |
| `SFT_SAVE_STEPS` | 200 | common | checkpoint interval |
| `SFT_NPROC`, `SFT_BATCH_SIZE`, `SFT_GRAD_ACCUM` | 8, 1, 4 | common | GPUs, sequences per GPU, accumulation (32 sequences per update) |
| `SFT_MAX_LEN` | 8192 (Gemma 9216) | common, `sft-gemma-4-31b.env` | longest sequence |
| `SFT_SAMPLING` | length-matched | common | training order (`train/sft_sampler.py`) |
| `SFT_LOSS_CHUNK` | 1024 | common | tokens per chunk of the loss (memory only) |
| `SFT_VAL`, `SFT_EVAL_STEPS` | 0, 100 | common | validation loss on or off, and its interval |
| `DATA_DIR`, `BASE_DIR`, `OUT`, `TRAIN_ENV`, `WANDB_PROJECT` | | machine (`train/sft.sh`) | data, base model, output, venv, W&B project |

GRPO (`grpo/t2i/launch/train.sh`, `run_relay.sh`, `vllm_node.sh`, `trainer_node.sh`):

| variable | paper value | set in | what it does |
|---|---|---|---|
| `GRPO_JUDGE` | image, code, imagecode, combined | arm | the reward (table in section 4) |
| `GRPO_STRIP_COMMENTS`, `GRPO_REMOVE_UNUSED` | 1, 1 (IR: 0, 0) | arm | clean the program before a judge reads it |
| `GRPO_JUDGE_MODEL`, `GRPO_JUDGE_EFFORT` | gpt-6.1-sol, medium | common | judge model and reasoning effort (relay and reward server) |
| `GRPO_JUDGE_MAX_OUTPUT_TOKENS` | 16000 | common | the judge's output-token cap |
| `GRPO_MAX_CALLS` | 30000 (avgR 60000) | common | the relay's call cap |
| `GRPO_RELAY_TIMEOUT_S` | 3600 | common | how long the reward server waits for a step's scores (the trainer waits 600 s longer) |
| `GRPO_STEPS` | 250 | common | updates; also the end of the linear LR schedule |
| `GRPO_GROUPS`, `GRPO_GROUP_SIZE` | 8, 8 | common | prompts per update, programs per prompt |
| `GRPO_LR`, `GRPO_LR_SCHEDULER` | 2e-5, linear | common | learning rate and schedule (no warm-up) |
| `GRPO_KL` | 0.02 | common | KL coefficient against the starting policy |
| `GRPO_MAX_GRAD_NORM` | 0.02 | common | gradient clipping |
| `GRPO_LORA_R`, `GRPO_LORA_ALPHA` | 64, 32 | common | LoRA size |
| `GRPO_SEED` | 42 | common | LoRA init, prompt order |
| `GRPO_PRECISION`, `GRPO_FP16_INIT_SCALE` | fp16, 1024 | common | trainer precision (bf16, fp16 with loss scaling, fp32 with TF32), fp16's starting loss scale |
| `GRPO_MAX_COMPLETION` | 8192 | common | new tokens per program |
| `GRPO_OFFLOAD_PARAMS` | false | common | FSDP2 CPU offload of the trainer weights; only for 40 GB GPUs |
| `PROMPT_SET` | ge2-prism | common | prompt file from `grpo/t2i/prompt_sets.tsv` (`GRPO_PROMPTS=<path>` overrides it) |
| `GRPO_STOP_FAILED_RATE`, `GRPO_STOP_PATIENCE` | 0.3, 3 | common | stop early when this share of programs fails for this many updates in a row |
| `GRPO_SAVE_STEPS`, `GRPO_KEEP_EVERY` | 5, 25 | common | checkpoint interval; adapters kept for evaluation |
| `GRPO_REPORT_TO` | wandb | common | `none` for smoke tests |
| `GRPO_RENDER_CONCURRENCY`, `GRPO_RENDER_TIMEOUT_MS` | 16, 60000 | common | browser pages at once, time per program |
| `GRPO_VLLM_DTYPE` | float16 | common | vLLM sampling dtype; follows `GRPO_PRECISION`. Keep them matched |
| `GRPO_SPEC_K` | 4 (Gemma 0) | common | MTP draft tokens; about 1.9x faster generation, same distribution |
| `GRPO_VLLM_MAX_SEQS`, `GRPO_VLLM_UTIL` | 64, 0.675 | common | vLLM concurrent sequences, GPU memory share |
| `GRPO_VLLM_MAX_MODEL_LEN` | 9216 | common | vLLM context length |
| `GRPO_VLLM_PORT`, `GRPO_REWARD_PORT`, `GRPO_STOP_PORT` | 8010, 8766, 8011 | common | vLLM server, reward service, the vLLM node's stop signal |
| `GRPO_MODEL`, `GRPO_OUTPUT` | | machine, required | starting policy, run directory |
| `GRPO_REPO` | this checkout | machine | the repository (set it under Slurm, which copies the script) |
| `GRPO_TRAIN_GPUS`, `GRPO_VLLM_GPUS` | 0-7 on each node | machine | trainer ranks and vLLM GPUs (defaults 0,1 and 2,3) |
| `GRPO_VLLM_HOST`, `GRPO_VLLM_NGPU`, `GRPO_VLLM_DP` | node B, 8, 2 | machine (`trainer_node.sh`) | vLLM on another node; engines (TP = GPUs / engines) |
| `GRPO_VLLM_BIND` | 0.0.0.0 on node B | machine (`vllm_node.sh`) | the address vLLM listens on (default 127.0.0.1) |
| `GRPO_TRAIN_ENV`, `GRPO_EVAL_ENV` | | machine | venvs (default `venvs/train`, `venvs/eval`) |
| `GRPO_TRITON_CACHE` | | machine | a warmed Triton cache directory; saves autotuning on the first updates |
| `GRPO_RENDER_ENV` | | machine | a script to source that puts node and Chrome's libraries on PATH |
| `GRPO_RUN_NAME`, `GRPO_WANDB_PROJECT`, `GRPO_WANDB_ENTITY`, `GRPO_WANDB_MODE` | | machine | W&B run name (default: the output directory's name), project, entity, mode (default online, offline without a login) |
| `GRPO_STALL_S`, `GRPO_STALL_GRACE_S` | | machine | the watchdog stops a trainer with no update for `GRPO_RELAY_TIMEOUT_S` + 600 s (4200 s) |
| `GRPO_MIN_FREE_GB`, `GRPO_SPACE_WAIT_S` | | machine | a checkpoint save waits up to 7200 s for 10 GB free disk |
| `GRPO_AMEND_RESUME`, `GRPO_RESUME_TEST_AT`, `GRPO_DRY_RUN` | | per launch | resume with changed source files; smoke-test stop and resume; print the settings only |
| `VLLM_NODE`, `TRAINER_HOST`, `WORK` | | machine (2 nodes) | node B's host name (`trainer_node.sh`); node A's, to stop when it is gone, and the scratch directory (`vllm_node.sh`) |
| `REMOTE`, `LOCAL`, `POLL_MS` | | machine (`run_relay.sh`) | the run's relay directory, the evidence directory, the poll interval (1000) |

Evaluation (`grpo/t2i/eval/run_inference.sh`): `EVAL_SETS` (bench for the paper), `EVAL_DTYPE` (bfloat16),
`EVAL_SPEC_K` (4), `EVAL_GPUS` (0-7), `EVAL_TP` (1), `EVAL_ATTN` (FLASH_ATTN), `EVAL_EVERY` (1), `EVAL_RENDER` (1).
Decoding, seeds and judge pins are in `data/eval/protocol.json`. `bench/render.py` sets `RENDER_DEVICE_SCALE=1` (the
browser's device scale factor) for the DPG-Bench and WISE renderer.
