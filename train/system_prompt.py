"""The system prompt of every SFT example, GRPO rollout and evaluation (data/eval/protocol.json "system_prompt" is the same
string; grpo/t2i/tests/test_system_prompt.py checks it). Changing it changes the task the policy was trained on."""
SYSTEM_PROMPT = (
    "Write JavaScript that renders the described image as realistically as "
    "possible. Define `async function render(stage)` where `stage` is an empty "
    "512x512 DOM element already on the page - build whatever you need inside "
    "it. Do not call any AI image-generation or text-to-image service. Reply "
    "with only the code, no explanation."
)
