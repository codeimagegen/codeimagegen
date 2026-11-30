import copy
import json
import tempfile
import unittest
from pathlib import Path

from grpo.t2i.resume import check_resume, record_relocation
from grpo.t2i.reward import RewardState
from grpo.t2i.trainer import FINGERPRINTED_SOURCES

ROOT = Path(__file__).resolve().parents[3]


def local_imports(path):
    """The repo files a fingerprinted source imports: grpo.* modules, train/ modules (on PYTHONPATH),
    and relative JS imports."""
    import ast, re
    text = (ROOT / path).read_text()
    if path.endswith(('.mjs', '.js')):
        return {str((ROOT / path).parent.joinpath(m).resolve().relative_to(ROOT)) for m in re.findall(r"from ['\"](\.{1,2}/[^'\"]+)['\"]", text)}
    found = set()
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:  # the module, or a submodule imported from it
            names = [node.module] + [f'{node.module}.{a.name}' for a in node.names]
        else:
            continue
        for name in names:
            for candidate in (name.replace('.', '/') + '.py', f'train/{name}.py'):
                if (ROOT / candidate).is_file() and (candidate.startswith('grpo/') or candidate.startswith('train/')):
                    found.add(candidate)
    return found


def runtime(model, output, prompts, triton):
    policy = dict(path=model, config_sha256='c' * 64, weights_sha256sums='w' * 64)
    return dict(arguments=dict(model=model, output=output, prompts=prompts, steps=6, lr=1e-5, save_steps=2),
                layout=dict(batch=16, accumulation=8), world_size=2,
                reward=dict(provenance=dict(policy=policy, judge=dict(relay_sha256='t' * 64)), group_size=8, groups_per_update=2),
                prompts_sha256='p' * 64, triton_cache_dir=triton,
                versions=dict(trl='1.12.0', torch='2.13.0'), fsdp_environment=dict(FSDP_OFFLOAD_PARAMS='true'),
                sources={'grpo/t2i/trainer.py': 's' * 64}, amendments=[])


HERE = runtime('/home/user/repo/x/policy', '/home/user/repo/x/run',
               '/home/user/repo/x/prompts.jsonl', '/home/user/repo/triton-cache-a100')
THERE = runtime('/data/proj/user/x/policy', '/data/proj/user/x/run', '/data/proj/user/x/prompts.jsonl',
                '/local/1001.sched/triton-cache')


class ResumeGuardTests(unittest.TestCase):
    def test_fingerprint_covers_every_repo_file_the_trainer_runs(self):
        # The rollout path's own code: a file left out could change between a run and its resume unnoticed
        # (strip_fence's file once was). Tests and the eval pipeline are not on it.
        listed = set(FINGERPRINTED_SOURCES)
        self.assertTrue(all((ROOT / p).is_file() for p in listed))
        self.assertIn('grpo/rendering.py', listed)
        missing = {(p, dep) for p in listed for dep in local_imports(p) if dep not in listed and dep != 'grpo/__init__.py'}
        self.assertEqual(missing, set())

    def test_cluster_move_is_allowed_and_recorded(self):
        history, moved = check_resume(HERE, THERE, None, 4, now=lambda: 1.)
        self.assertEqual(history, [])
        self.assertEqual(set(moved['changed']), {'model', 'output', 'prompts', 'triton_cache_dir', 'policy_path'})
        with tempfile.TemporaryDirectory() as d:
            record_relocation(Path(d), moved)
            self.assertEqual(json.loads((Path(d) / 'relocations.jsonl').read_text())['resumed_from_step'], 4)

    def test_same_place_records_nothing(self):
        self.assertEqual(check_resume(HERE, copy.deepcopy(HERE), None, 4), ([], None))

    def test_content_changes_still_fail_after_a_move(self):
        for change in (lambda r: r.update(prompts_sha256='q' * 64),
                       lambda r: r['reward']['provenance']['policy'].update(weights_sha256sums='v' * 64),
                       lambda r: r['arguments'].update(lr=2e-5),
                       lambda r: r['versions'].update(torch='2.14.0'),
                       lambda r: r.update(world_size=4),
                       lambda r: r['fsdp_environment'].update(FSDP_OFFLOAD_PARAMS='false')):
            moved = copy.deepcopy(THERE);change(moved)
            with self.assertRaises(ValueError):
                check_resume(HERE, moved, None, 4)
            with self.assertRaises(ValueError):  # an amendment reason cannot excuse them either
                check_resume(HERE, moved, 'reason', 4)

    def test_sampler_and_wandb_project_must_match(self):
        base = copy.deepcopy(HERE)
        base.update(vllm=dict(version='0.27.1', dtype='float16', tensor_parallel='4', speculative_tokens='4'),
                    wandb=dict(entity='my-team', project='cig'))
        for change in (lambda r: r['vllm'].update(version='0.28.0'), lambda r: r['vllm'].update(dtype='bfloat16'),
                       lambda r: r['vllm'].update(tensor_parallel='2'), lambda r: r['vllm'].update(speculative_tokens='0'),
                       lambda r: r['wandb'].update(project='another-project')):
            later = copy.deepcopy(base); change(later)
            with self.assertRaises(ValueError):
                check_resume(base, later, None, 4)
            with self.assertRaises(ValueError):
                check_resume(base, later, 'reason', 4)
        self.assertEqual(check_resume(base, copy.deepcopy(base), None, 4), ([], None))

    def test_keep_every_is_retention_not_configuration(self):
        # A checkpoint from before --keep-every existed still resumes, and the interval may change between launches.
        for keep in (25, 50):
            later = copy.deepcopy(HERE); later['arguments']['keep_every'] = keep
            self.assertEqual(check_resume(HERE, later, None, 4), ([], None))

    def test_source_change_still_needs_an_amendment(self):
        moved = copy.deepcopy(THERE);moved['sources']['grpo/t2i/trainer.py'] = 'n' * 64
        with self.assertRaises(ValueError):
            check_resume(HERE, moved, None, 4)
        history, _ = check_resume(HERE, moved, 'cross-cluster guard', 4, now=lambda: 1.)
        self.assertEqual(history[0]['reason'], 'cross-cluster guard')


class RewardRestoreTests(unittest.TestCase):
    def test_restore_accepts_moved_policy_but_not_different_weights(self):
        with tempfile.TemporaryDirectory() as d:
            saved = RewardState(judge='imagecode', provenance=copy.deepcopy(HERE['reward']['provenance']))
            saved.step = 4;path = Path(d) / 'reward-state.json';saved.save(path)
            moved = RewardState(judge='imagecode', provenance=copy.deepcopy(THERE['reward']['provenance']))
            moved.restore(path);self.assertEqual(moved.step, 4)
            other = copy.deepcopy(THERE['reward']['provenance']);other['policy']['weights_sha256sums'] = 'v' * 64
            with self.assertRaises(ValueError):
                RewardState(judge='imagecode', provenance=other).restore(path)


if __name__ == '__main__':
    unittest.main()
