# Data

| folder | what it is |
|---|---|
| `eval/` | the fixed evaluation inputs: GenEval2 and PRISM-Bench cases, validation cases, the protocol (decoding, seeds, judge pins) and the PRISM-Bench rubrics. `eval/README.md` describes each file |
| `grpo-prompts/` | the GRPO training prompts (`train.jsonl`: 1,000 GenEval2-style and 1,000 PRISM-style prompts from FLUX-Reason-6M captions) and how they were selected (`manifest.json`). The prompt set is shipped as it is; the selection scripts are not part of this repository |
| `sft-manifests/` | the manifests of the SFT data set, which is downloaded and checked by `train/fetch_sft_data.py` |

The DPG-Bench and WISE cases are not shipped: `bench/build_cases.py` builds them from the upstream files.
