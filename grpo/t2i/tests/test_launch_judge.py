"""The GRPO and SFT launchers: they refuse to start without a run config or a judge, start with each config, and
resolve each paper config to the paper's settings, passed explicitly to the trainer, the reward server and the relay
(no code default applies silently). Runs the launchers in dry-run mode with stub node and nvidia-smi (no GPU, no
network)."""
import glob
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
VALID = ['image', 'code', 'imagecode', 'combined', 'imagecode-look', 'combined-look', 'imagecode-struct',
         'combined-aesthetics', 'imagecode-aesthetics']
CONFIGS = sorted(Path(p).name for p in glob.glob(str(ROOT / 'configs/grpo-*.env')) if 'common' not in p)

# The paper's GRPO settings (shared by every arm), as the launcher resolves them.
PAPER = dict(GRPO_STEPS='250', GRPO_GROUPS='8', GRPO_GROUP_SIZE='8', GRPO_LR='2e-5', GRPO_LR_SCHEDULER='linear',
             GRPO_KL='0.02', GRPO_MAX_GRAD_NORM='0.02', GRPO_LORA_R='64', GRPO_LORA_ALPHA='32', GRPO_SEED='42',
             GRPO_PRECISION='fp16', GRPO_FP16_INIT_SCALE='1024', GRPO_VLLM_DTYPE='float16', GRPO_SPEC_K='4',
             GRPO_VLLM_MAX_SEQS='64', GRPO_VLLM_UTIL='0.675', GRPO_VLLM_MAX_MODEL_LEN='9216', GRPO_OFFLOAD_PARAMS='false',
             PROMPT_SET='ge2-prism', GRPO_SAVE_STEPS='5', GRPO_KEEP_EVERY='25', GRPO_STOP_FAILED_RATE='0.3',
             GRPO_STOP_PATIENCE='3', GRPO_REPORT_TO='wandb', GRPO_MAX_COMPLETION='8192', GRPO_RENDER_CONCURRENCY='16',
             GRPO_RENDER_TIMEOUT_MS='60000', GRPO_JUDGE_MODEL='gpt-6.1-sol', GRPO_JUDGE_EFFORT='medium',
             GRPO_JUDGE_MAX_OUTPUT_TOKENS='16000', GRPO_RELAY_TIMEOUT_S='3600', GRPO_VLLM_PORT='8010',
             GRPO_REWARD_PORT='8766', GRPO_STOP_PORT='8011')
# Per arm: judge, comment stripping, unused-code removal, relay call cap.
ARMS = {'grpo-ir.env': ('image', '0', '0', '30000'), 'grpo-pr.env': ('code', '1', '1', '30000'),
        'grpo-ipr.env': ('imagecode', '1', '1', '30000'), 'grpo-avgr.env': ('combined', '1', '1', '60000'),
        'grpo-imagecode-look.env': ('imagecode-look', '1', '1', '30000'),
        'grpo-imagecode-struct.env': ('imagecode-struct', '1', '1', '30000'),
        'grpo-imagecode-aesthetics.env': ('imagecode-aesthetics', '1', '1', '30000'),
        'grpo-combined-look.env': ('combined-look', '1', '1', '60000'),
        'grpo-combined-aesthetics.env': ('combined-aesthetics', '1', '1', '60000')}


def run(script, tmp, **env):
    """Run a launcher with stub `node` and `nvidia-smi` that only print their arguments."""
    bin_dir = Path(tmp) / 'bin'
    bin_dir.mkdir(exist_ok=True)
    for name in ('node', 'nvidia-smi'):
        stub = bin_dir / name
        stub.write_text(f'#!/bin/sh\necho "{name} $*"\nexit 3\n')
        stub.chmod(stub.stat().st_mode | stat.S_IEXEC)
    full = {'PATH': f'{bin_dir}:/usr/bin:/bin', 'HOME': tmp, 'GRPO_REPO': str(ROOT), **env}
    return subprocess.run(['bash', str(ROOT / script)], capture_output=True, text=True, env=full, cwd=ROOT, timeout=60)


def dry_run(config, tmp, **env):
    r = run('grpo/t2i/launch/train.sh', tmp, GRPO_CONFIG=str(ROOT / 'configs' / config), GRPO_DRY_RUN='1',
            GRPO_MODEL=f'{tmp}/policy', GRPO_OUTPUT=f'{tmp}/out', **env)
    assert r.returncode == 0, r.stderr
    settings = dict(line.split('=', 1) for line in r.stdout.splitlines() if '=' in line and not line.startswith('###'))
    lines = {k: line for line in r.stdout.splitlines() for k in ('reward server', 'trainer') if line.startswith(f'### {k}:')}
    return settings, lines


def flags(line):
    """--flag value pairs of a printed command line (a flag followed by another flag is a switch: True)."""
    words, out = line.split(': ', 1)[1].split(), {}
    for i, w in enumerate(words):
        if w.startswith('--'):
            out[w] = words[i + 1] if i + 1 < len(words) and not words[i + 1].startswith('--') else True
    return out


class LaunchJudge(unittest.TestCase):
    def test_check_judge_refuses_unset_unknown_and_prism(self):
        for env in ({}, {'GRPO_JUDGE': ''}, {'GRPO_JUDGE': 'gpt'}, {'GRPO_JUDGE': 'prism'}):
            r = subprocess.run(['bash', '-c', f'source {ROOT}/grpo/t2i/launch/check_judge.sh; echo passed'],
                               capture_output=True, text=True, env={'PATH': '/usr/bin:/bin', **env})
            self.assertNotEqual(r.returncode, 0, env)
            self.assertIn('GRPO_JUDGE', r.stderr)
            self.assertNotIn('passed', r.stdout)

    def test_check_judge_accepts_every_valid_judge(self):
        for judge in VALID:
            r = subprocess.run(['bash', '-c', f'source {ROOT}/grpo/t2i/launch/check_judge.sh; echo passed'],
                               capture_output=True, text=True, env={'PATH': '/usr/bin:/bin', 'GRPO_JUDGE': judge})
            self.assertEqual((r.returncode, r.stdout.strip()), (0, 'passed'), judge)

    def test_every_launcher_refuses_without_a_config_and_lists_them(self):
        for script in ('train.sh', 'run_relay.sh', 'vllm_node.sh', 'trainer_node.sh'):
            for env in ({}, {'GRPO_CONFIG': '/nonexistent.env'}):
                with tempfile.TemporaryDirectory() as t:
                    r = run(f'grpo/t2i/launch/{script}', t, GRPO_JUDGE='imagecode', GRPO_OUTPUT=f'{t}/out',
                            GRPO_MODEL=f'{t}/m', VLLM_NODE='x', **env)
                self.assertEqual(r.returncode, 1, (script, env))
                self.assertIn('set GRPO_CONFIG to a run config', r.stderr, script)
                self.assertIn('configs/grpo-ipr.env', r.stderr, script)
                self.assertNotIn('nvidia-smi', r.stdout, script)  # refused before touching the GPUs
                self.assertNotIn('node ', r.stdout, script)

    def test_train_sh_starts_with_each_config(self):   # does NOT refuse: goes on to the GPU check
        for config in CONFIGS:
            with tempfile.TemporaryDirectory() as t:
                r = run('grpo/t2i/launch/train.sh', t, GRPO_CONFIG=str(ROOT / 'configs' / config),
                        GRPO_MODEL=f'{t}/policy', GRPO_OUTPUT=f'{t}/out')
                written = (Path(t) / 'out/resolved-config.env').read_text()
            self.assertNotIn('unset run settings', r.stderr, config)
            self.assertIn('nvidia-smi', r.stdout, config)
            self.assertIn(f'GRPO_JUDGE={ARMS[config][0]}\n', written, config)

    def test_a_config_without_a_setting_is_refused(self):
        with tempfile.TemporaryDirectory() as t:
            cfg = Path(t) / 'grpo-partial.env'
            cfg.write_text('export GRPO_JUDGE=imagecode GRPO_STEPS=10\n')
            r = run('grpo/t2i/launch/train.sh', t, GRPO_CONFIG=str(cfg), GRPO_MODEL=f'{t}/p', GRPO_OUTPUT=f'{t}/o')
        self.assertEqual(r.returncode, 1)
        self.assertIn('unset run settings', r.stderr)
        self.assertIn('GRPO_LR', r.stderr)
        self.assertNotIn('nvidia-smi', r.stdout)

    def test_each_config_resolves_to_the_paper_settings(self):
        for config in CONFIGS:
            with tempfile.TemporaryDirectory() as t:
                settings, _ = dry_run(config, t)
            judge, strip, unused, calls = ARMS[config]
            want = dict(PAPER, GRPO_JUDGE=judge, GRPO_STRIP_COMMENTS=strip, GRPO_REMOVE_UNUSED=unused, GRPO_MAX_CALLS=calls)
            self.assertEqual({k: settings.get(k) for k in want}, want, config)

    def test_the_paper_settings_reach_the_trainer_and_the_reward_server_explicitly(self):
        for config in ('grpo-ir.env', 'grpo-ipr.env', 'grpo-avgr.env'):
            with tempfile.TemporaryDirectory() as t:
                _, lines = dry_run(config, t)
            tr, rw = flags(lines['trainer']), flags(lines['reward server'])
            self.assertEqual({k: tr[k] for k in ('--steps', '--group-size', '--groups-per-update', '--lr', '--lr-scheduler',
                                                 '--kl', '--max-grad-norm', '--lora-r', '--lora-alpha', '--seed',
                                                 '--precision', '--fp16-init-scale', '--save-steps', '--keep-every',
                                                 '--stop-failed-rate', '--stop-patience', '--max-completion',
                                                 '--render-concurrency', '--render-timeout-ms', '--vllm-port',
                                                 '--reward-url', '--report-to')},
                             {'--steps': '250', '--group-size': '8', '--groups-per-update': '8', '--lr': '2e-5',
                              '--lr-scheduler': 'linear', '--kl': '0.02', '--max-grad-norm': '0.02', '--lora-r': '64',
                              '--lora-alpha': '32', '--seed': '42', '--precision': 'fp16', '--fp16-init-scale': '1024',
                              '--save-steps': '5', '--keep-every': '25', '--stop-failed-rate': '0.3', '--stop-patience': '3',
                              '--max-completion': '8192', '--render-concurrency': '16', '--render-timeout-ms': '60000',
                              '--vllm-port': '8010', '--reward-url': 'http://127.0.0.1:8766', '--report-to': 'wandb'}, config)
            self.assertTrue(tr['--prompts'].endswith('data/grpo-prompts/train.jsonl'))
            self.assertEqual((rw['--judge'], rw['--group-size'], rw['--groups-per-update'], rw['--max-completion'],
                              rw['--relay-timeout-s'], rw['--port']), (ARMS[config][0], '8', '8', '8192', '3600', '8766'))
            self.assertEqual('--strip-comments' in rw, ARMS[config][1] == '1', config)
            self.assertEqual('--remove-unused' in rw, ARMS[config][2] == '1', config)

    def test_command_line_wins_over_the_config(self):
        with tempfile.TemporaryDirectory() as t:
            settings, lines = dry_run('grpo-ipr.env', t, GRPO_LR='1e-5', GRPO_STEPS='6', GRPO_PRECISION='bf16')
        self.assertEqual((settings['GRPO_LR'], settings['GRPO_STEPS'], settings['GRPO_VLLM_DTYPE']), ('1e-5', '6', 'bfloat16'))
        self.assertEqual(flags(lines['trainer'])['--lr'], '1e-5')

    def test_strip_comments_refused_for_the_image_judge(self):
        with tempfile.TemporaryDirectory() as t:
            r = run('grpo/t2i/launch/train.sh', t, GRPO_CONFIG=str(ROOT / 'configs/grpo-ir.env'), GRPO_STRIP_COMMENTS='1',
                    GRPO_DRY_RUN='1', GRPO_MODEL=f'{t}/p', GRPO_OUTPUT=f'{t}/o')
        self.assertEqual(r.returncode, 1)
        self.assertIn('GRPO_STRIP_COMMENTS=1 is for the judges that read the program', r.stderr)

    def test_run_relay_passes_each_configs_judge_cap_and_cleaning(self):
        for config, (judge, strip, unused, calls) in ARMS.items():
            with tempfile.TemporaryDirectory() as t:
                r = run('grpo/t2i/launch/run_relay.sh', t, GRPO_CONFIG=str(ROOT / 'configs' / config), GRPO_OUTPUT=f'{t}/out')
            self.assertIn(f'--judge {judge} ', r.stdout, config)
            self.assertIn(f'--max-calls {calls}', r.stdout, config)
            self.assertIn('--poll-ms 1000', r.stdout, config)
            self.assertEqual('--strip-comments' in r.stdout, strip == '1', config)
            self.assertEqual('--remove-unused' in r.stdout, unused == '1', config)
            self.assertNotIn('--templates', r.stdout)

    def test_sft_launcher_refuses_without_a_config(self):
        for env in ({}, {'SFT_CONFIG': '/nonexistent.env'}, {'GRPO_CONFIG': str(ROOT / 'configs/sft-qwen3.8-27b.env')}):
            with tempfile.TemporaryDirectory() as t:
                r = run('train/sft.sh', t, **env)
            self.assertEqual(r.returncode, 1, env)
            self.assertIn('set SFT_CONFIG to a run config', r.stderr)
            self.assertIn('configs/sft-qwen3.8-27b.env', r.stderr)


if __name__ == '__main__':
    unittest.main()
