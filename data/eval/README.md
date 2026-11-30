# Evaluation cases

The fixed inputs of the evaluation (`grpo/t2i/eval/`). `grpo/t2i/eval/cases.py` loads them and checks each file it
reads against `SHA256SUMS`, and every seed against the rule 130000 + 1000 * index + rollout.

| file | what it is | read by |
|---|---|---|
| `endpoint-cases.jsonl` | 1,500 benchmark cases, one per prompt: 800 GenEval2 (with their VQA atoms) and 700 PRISM-Bench | set `bench` |
| `validation-cases.jsonl` | 382 cases: 191 held-out SFT prompts x 2 seeds, with a PRISM category each | set `val-sft` |
| `validation-fresh-v1-cases.jsonl` | 480 cases: 100 GenEval2-style and 140 PRISM-style prompts x 2 seeds, none in the training data | set `val-ge2-prism` |
| `validation-prompts-corrected.jsonl` | the 191 prompts behind `validation-cases.jsonl`, with their family and PRISM category | not read by code (source of the val-sft cases) |
| `protocol.json` | decoding settings, system prompt, seed rule and judge pins (GenEval2 scorer sha256, Qwen3-VL revision, PRISM request) | `generate.py`, `score_geneval.py`, `score_prism.mjs` |
| `prism-templates.json` | the official PRISM-Bench rubrics: one alignment rubric per category and the shared aesthetics rubric | `score_prism.mjs`, the PRISM judge relay |
| `gallery-prompt-ids.json` | the validation prompts shown in the summary gallery | `summarize.py` |
| `dpg-cases.jsonl`, `wise-cases.jsonl` and the two `-manifest.json` files | DPG-Bench (1,065) and WISE (1,000), one case per prompt; not shipped | built by `bench/build_cases.py`; sets `dpg`, `wise` |

Each case line has `case_id` (one sampled output), `prompt_id`, `prompt`, `benchmark`, `rollout`, `seed` and the
benchmark's own annotations. Use the given seeds; never renumber them for a subset (`run_inference.sh` takes every
K-th case with `EVAL_EVERY`, keeping each case's seed). The two validation sets are alternatives: load one at a time.

How scores are aggregated (`grpo/t2i/eval/summarize.py`): a program that leaves no image (code error, or a timeout
after one isolated re-run) scores 0; images flagged as low-variance (pixel std < 16) are still scored. The two samples
of a validation prompt are averaged, never the better one taken. GenEval2 reports the per-image soft-TIFA AM and GM
averaged over images; PRISM-Bench reports alignment and aesthetics separately. A rendered image without a judgement is
reported as missing, not as 0.

`validation-fresh-v1-cases.jsonl` differs from the file the paper's runs used in one place: an email address in one
prompt (both of its cases) is replaced with `[email]` (the original's sha256 was
2734ddcd8ceab376673f535260e9cd968120ff10a854c3a21496cd6fc00414e3).
