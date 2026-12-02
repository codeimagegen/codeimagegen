## Code-based Image Generation: Benchmarking, Baselines, and Improved Rewards

Pictor-27B, our released model, is on Hugging Face: https://huggingface.co/CodeImageGen/Pictor-27B

[![arXiv](https://img.shields.io/badge/arXiv-2612.02434-b31b1b.svg)](https://arxiv.org/abs/2612.02434)&nbsp;
[![Project page](https://img.shields.io/badge/Project-page-blue.svg)](https://codeimagegen.github.io)&nbsp;
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-models%20%26%20data-yellow.svg)](https://huggingface.co/CodeImageGen)

<p align="center">
  <img src="assets/teaser.png" width="75%">
</p>

In code-based image generation, a language model writes a program and a renderer turns it into an image, so every
image can be read, edited and redrawn at any resolution. We post-train Qwen3.8-27B for it with SFT from a mix of
GPT teachers, then GRPO, and find that a judge shown both the program and the rendered image is a better reward than
either alone: +18.0 GenEval2 GM over the base model, against +15.5 for the program and +14.3 for the image.

This repository has the code for training, generating images and evaluating on GenEval2, PRISM-Bench, DPG-Bench
and WISE.

```
@article{wang2026codeimagegen,
  title   = {Code-based Image Generation: Benchmarking, Baselines, and Improved Rewards},
  author  = {Wang, Nicole and Liang, Zhanhao and Leng, Xingjian and Zheng, Liang},
  journal = {arXiv preprint arXiv:2612.02434},
  year    = {2026}
}
```

### Models and data



**Start here:** [Pictor-27B](https://huggingface.co/CodeImageGen/Pictor-27B), our released model. The others are the paper's comparison models. Every model is full
merged fp16 weights, ready to generate. All of them are on our [Hugging Face page](https://huggingface.co/CodeImageGen).

| model | base | training | reward | GenEval2 GM | download |
|---|---|---|---|---|---|
| Pictor-27B | Qwen3.8-27B | SFT + GRPO | IPR (image + program) | **49.5** | [🤗 model](https://huggingface.co/CodeImageGen/Pictor-27B) |
| Pictor-27B-ablation-avgR | Qwen3.8-27B | SFT + GRPO | avgR (mean of IR and PR) | 48.3 | [🤗 model](https://huggingface.co/CodeImageGen/Pictor-27B-ablation-avgR) |
| Pictor-27B-ablation-PR | Qwen3.8-27B | SFT + GRPO | PR (program) | 47.0 | [🤗 model](https://huggingface.co/CodeImageGen/Pictor-27B-ablation-PR) |
| Pictor-27B-ablation-IR | Qwen3.8-27B | SFT + GRPO | IR (image) | 45.8 | [🤗 model](https://huggingface.co/CodeImageGen/Pictor-27B-ablation-IR) |
| Pictor-27B-SFT | Qwen3.8-27B | SFT | | 43.9 | [🤗 model](https://huggingface.co/CodeImageGen/Pictor-27B-SFT) |
| Pictor-9B | Qwen3.5-9B | SFT + GRPO | IPR (image + program) | 38.4 | [🤗 model](https://huggingface.co/CodeImageGen/Pictor-9B) |
| Pictor-9B-SFT | Qwen3.5-9B | SFT | | 26.4 | [🤗 model](https://huggingface.co/CodeImageGen/Pictor-9B-SFT) |

| dataset | what | download |
|---|---|---|
| Pictor-SFT-35k | 35k prompt and program pairs from GPT-5.6 teachers, used for SFT | [🤗 dataset](https://huggingface.co/datasets/CodeImageGen/Pictor-SFT-35k) |

GRPO models are at step 250. Each 27B model is about 55 GB, each 9B model about 18 GB.

### Installation

Linux with NVIDIA GPUs and a CUDA 13 driver, Python 3.12 with its headers (`python3.12-dev` on Ubuntu), Node 22, GCC 11 or newer (`g++ --version`; on older systems load a newer gcc module or set `CXX`). macOS is not supported.

Download the code:
```
git clone https://github.com/codeimagegen/codeimagegen.git
cd codeimagegen
```

Make the environments (`venvs/train`, `venvs/eval` and the npm packages; it ends with `done: ./venvs/train ./venvs/eval`):
```
bash envs/setup_envs.sh
cp .env.example .env              # add OPENAI_API_KEY
venvs/train/bin/hf auth login
```

If Chrome fails to launch ("Failed to launch the browser"), install its system libraries (Ubuntu):
```
sudo apt-get install -y libatk1.0-0 libatk-bridge2.0-0 libcups2 libxkbcommon0 libxcomposite1 libxdamage1 libxrandr2 libgbm1 libpango-1.0-0 libasound2
```

### Generate an image

One prompt, one GPU (80 GB for the 27B model):
```
venvs/train/bin/python -m grpo.t2i.eval.generate_one --model CodeImageGen/Pictor-27B \
  --prompt "a red fox sitting in the snow" --out fox.png
```
This writes `fox.png`, the program `fox.js` and the raw model output `fox.txt`. To render a program you already
have: `node renderer/render_one.mjs program.js out.png`.

### Dataset

Download the SFT data and check every file against its sha256:
```
venvs/eval/bin/python train/fetch_sft_data.py geneval-flux --repo CodeImageGen/Pictor-SFT-35k --out data/sft/geneval-flux
```
The GRPO prompts (`data/grpo-prompts/`) and the GenEval2 and PRISM-Bench cases (`data/eval/`) are in this repository.

### Training

Each stage needs one node of 8 GPUs with 80 GB each.

SFT:
```
SFT_CONFIG=configs/sft-qwen3.8-27b.env bash train/sft.sh
```

Merge the SFT adapter in fp16 and add the MTP head:
```
bash grpo/t2i/launch/prepare_policy.sh runs/sft-qwen3.8-27b/checkpoint-2200 float16 runs/policies/sft-fp16-mtp
```

GRPO with the IPR reward on one node (4 GPUs train, 4 serve vLLM). Start the judge relay first, in its own terminal:
```
export GRPO_CONFIG=configs/grpo-ipr.env GRPO_OUTPUT=$PWD/runs/grpo-ipr
bash grpo/t2i/launch/run_relay.sh
```
then the trainer, with the same exports:
```
GRPO_MODEL=$PWD/runs/policies/sft-fp16-mtp GRPO_TRAIN_GPUS=0,1,2,3 GRPO_VLLM_GPUS=4,5,6,7 \
  bash grpo/t2i/launch/train.sh
```
The paper used two nodes; see [docs/RUNNING.md](docs/RUNNING.md#two-nodes-the-papers-layout). A run of 250 updates
makes about 16,000 judge calls. Running the same command again resumes from the newest checkpoint.

### Evaluation

Fetch the GenEval2 code and judge weights once (PRISM-Bench needs nothing extra):
```
bash bench/fetch.sh geneval2
```

GenEval2 and PRISM-Bench for one of our models. The scripts need a local directory, so download it first:
```
venvs/train/bin/hf download CodeImageGen/Pictor-27B --local-dir runs/policies/Pictor-27B
EVAL_SETS=bench EVAL_GPUS=0,1,2,3,4,5,6,7 bash grpo/t2i/eval/run_inference.sh runs/policies/Pictor-27B runs/eval/Pictor-27B
EVAL_GPUS=0,1,2,3,4,5,6,7 bash grpo/t2i/eval/score_geneval.sh runs/eval/Pictor-27B
node --env-file=.env grpo/t2i/eval/score_prism.mjs runs/eval/Pictor-27B
venvs/train/bin/python -m grpo.t2i.eval.summarize --policies Pictor-27B
```
`EVAL_GPUS` picks the GPUs (default all 8). Your own GRPO run works the same once merged into a policy
([docs/RUNNING.md](docs/RUNNING.md#5-evaluation)).
DPG-Bench and WISE: [docs/RUNNING.md](docs/RUNNING.md#dpg-bench-and-wise).

### Rewards

The paper's four GRPO runs differ only in what the judge (`gpt-6.1-sol`) is shown:

| reward | judge sees | config |
|---|---|---|
| IR | the image | `configs/grpo-ir.env` |
| PR | the program (comments and unused code removed) | `configs/grpo-pr.env` |
| IPR | the program and the image, in one call | `configs/grpo-ipr.env` |
| avgR | the mean of the PR and IR scores | `configs/grpo-avgr.env` |

The other `configs/grpo-*.env` files are the supplementary variants. To change a setting, edit the config or set it
on the command line (`GRPO_LR=1e-5 bash ...`). `GRPO_DRY_RUN=1` prints the resolved settings without starting. Every
setting is listed in [docs/RUNNING.md](docs/RUNNING.md#8-all-settings).

### Repository layout

| folder | what |
|---|---|
| `configs/` | the settings of the paper's runs, one file per run |
| `train/` | SFT |
| `grpo/t2i/` | GRPO trainer, judge relay and rewards; `eval/` generates and scores the benchmarks |
| `renderer/` | runs a program in headless Chrome and saves the image |
| `bench/` | DPG-Bench and WISE |
| `data/` | GRPO prompts, GenEval2 and PRISM-Bench cases |
| `envs/` | pinned Python environments |

Tests (CPU only, no network): `PY=venvs/eval/bin/python TPY=venvs/train/bin/python bash docs/run_tests.sh`

### License

Code: Apache-2.0 (`LICENSE`). The prompts come from [FLUX-Reason-6M](https://huggingface.co/datasets/LucasFang/FLUX-Reason-6M)
(Apache-2.0). The GenEval2 and PRISM-Bench cases in `data/eval/` keep their benchmarks' licenses. Released models
follow their base model's license (Apache-2.0). The SFT dataset, Pictor-SFT-35k, is CC BY 4.0.

