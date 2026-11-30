"""The look-question judges on the reward side: imagecode-look and combined-look are bound to relay_look.mjs, accept
their own judgements and refuse the trained judges' (and the other way round)."""
import hashlib
import unittest
from pathlib import Path

from grpo.t2i.reward import JUDGES, check_code_judgement, check_combined_judgement
from grpo.t2i.reward_server import JUDGE_FILES, judge_hash, judge_record

T2I = Path(__file__).resolve().parents[1]
CODE, IMAGE = 'c' * 64, 'i' * 64


IMAGE_ONLY = ('image', 'image-look', 'image-aesthetics')   # no program, so the relay records no remove_unused for them


def result(judge, score, strip=False, unused=False):
    return dict(score=score, code_sha256=CODE, image_sha256=IMAGE, judge='gpt-6.1-sol', effort='medium', input=judge,
                strip_comments=strip, relay_sha256=judge_hash(judge), **({} if judge in IMAGE_ONLY else dict(remove_unused=unused)))


def combined(image_judge, code_score=70, image_score=50):
    c, im = result('code', code_score, strip=True), result(image_judge, image_score)
    return dict(code=c, image=im, code_score=code_score, image_score=image_score, code_sha256=CODE, image_sha256=IMAGE)


class LookJudges(unittest.TestCase):
    def test_hashes_cover_relay_look_and_relay_code(self):
        want = hashlib.sha256((T2I / 'relay_look.mjs').read_bytes() + (T2I / 'relay_code.mjs').read_bytes()).hexdigest()
        self.assertEqual(judge_hash('imagecode-look'), want)
        self.assertEqual(judge_hash('image-look'), want)

    def test_trained_judges_keep_their_hashes(self):
        self.assertEqual(JUDGE_FILES['code'], ('relay_code.mjs',))
        self.assertEqual(JUDGE_FILES['imagecode'], ('relay_code.mjs',))
        self.assertEqual(JUDGE_FILES['image'], ('relay_image.mjs', 'relay_code.mjs'))
        self.assertNotEqual(judge_hash('image'), judge_hash('image-look'))

    def test_imagecode_look_accepts_its_own_judgement(self):
        self.assertEqual(check_code_judgement(result('imagecode-look', 61, strip=True), CODE, judge_record('imagecode-look', True)), 6.1)
        self.assertEqual(JUDGES['imagecode-look']['check'], check_code_judgement)
        self.assertTrue(JUDGES['imagecode-look']['image'])

    def test_imagecode_look_refuses_the_trained_joint_judgement_and_the_reverse(self):
        with self.assertRaisesRegex(ValueError, 'bound to'):
            check_code_judgement(result('imagecode', 61, strip=True), CODE, judge_record('imagecode-look', True))
        with self.assertRaisesRegex(ValueError, 'bound to'):
            check_code_judgement(result('imagecode-look', 61, strip=True), CODE, judge_record('imagecode', True))

    def test_combined_look_is_the_mean_of_the_code_and_look_scores(self):
        bound = dict(code=judge_record('code', True), image=judge_record('image-look', False))
        self.assertEqual(check_combined_judgement(combined('image-look', 70, 50), CODE, bound), 6.0)
        self.assertEqual(JUDGES['combined-look']['check'], check_combined_judgement)
        self.assertEqual(JUDGES['combined-look']['fields'], JUDGES['combined']['fields'])

    def test_combined_look_refuses_a_trained_image_judgement_and_combined_refuses_a_look_one(self):
        look = dict(code=judge_record('code', True), image=judge_record('image-look', False))
        trained = dict(code=judge_record('code', True), image=judge_record('image', False))
        with self.assertRaisesRegex(ValueError, 'bound to'):
            check_combined_judgement(combined('image'), CODE, look)
        with self.assertRaisesRegex(ValueError, 'bound to'):
            check_combined_judgement(combined('image-look'), CODE, trained)
        self.assertEqual(check_combined_judgement(combined('image'), CODE, trained), 6.0)   # the trained combined judge still passes

    def test_struct_and_aesthetics_judges_accept_their_own_and_refuse_the_others(self):
        self.assertEqual(check_code_judgement(result('imagecode-struct', 58, strip=True), CODE, judge_record('imagecode-struct', True)), 5.8)
        with self.assertRaisesRegex(ValueError, 'bound to'):
            check_code_judgement(result('imagecode-look', 58, strip=True), CODE, judge_record('imagecode-struct', True))
        aes = dict(code=judge_record('code', True), image=judge_record('image-aesthetics', False))
        self.assertEqual(check_combined_judgement(combined('image-aesthetics', 70, 50), CODE, aes), 6.0)
        for other in ('image', 'image-look'):
            with self.assertRaisesRegex(ValueError, 'bound to'):
                check_combined_judgement(combined(other), CODE, aes)
        look = dict(code=judge_record('code', True), image=judge_record('image-look', False))
        self.assertEqual(check_combined_judgement(combined('image-look', 70, 50), CODE, look), 6.0)   # combined-look still passes
        self.assertEqual(JUDGES['combined-aesthetics']['fields'], JUDGES['combined']['fields'])

    def test_imagecode_aesthetics_accepts_its_own_judgement_and_refuses_the_other_joint_ones(self):
        self.assertEqual(check_code_judgement(result('imagecode-aesthetics', 57, strip=True), CODE, judge_record('imagecode-aesthetics', True)), 5.7)
        for other in ('imagecode-look', 'imagecode-struct'):
            with self.assertRaisesRegex(ValueError, 'bound to'):
                check_code_judgement(result(other, 57, strip=True), CODE, judge_record('imagecode-aesthetics', True))
        self.assertEqual(check_code_judgement(result('imagecode-look', 58, strip=True), CODE, judge_record('imagecode-look', True)), 5.8)   # imagecode-look still passes

    def test_remove_unused_binds_the_joint_judges_and_not_the_image_only_ones(self):
        for joint in ('imagecode-aesthetics', 'imagecode-look', 'imagecode-struct'):
            self.assertEqual(check_code_judgement(result(joint, 57, strip=True, unused=True), CODE, judge_record(joint, True, True)), 5.7)
            with self.assertRaisesRegex(ValueError, 'bound to'):   # judged without it, bound with it, and the reverse
                check_code_judgement(result(joint, 57, strip=True), CODE, judge_record(joint, True, True))
            with self.assertRaisesRegex(ValueError, 'bound to'):
                check_code_judgement(result(joint, 57, strip=True, unused=True), CODE, judge_record(joint, True, False))
        aes = dict(code=judge_record('code', True, True), image=judge_record('image-aesthetics', False, True))
        self.assertNotIn('remove_unused', aes['image'])   # the image-only judge is not bound to a setting it cannot have
        both = dict(combined('image-aesthetics', 70, 50), code=result('code', 70, strip=True, unused=True))
        self.assertEqual(check_combined_judgement(both, CODE, aes), 6.0)
        with self.assertRaisesRegex(ValueError, 'bound to'):
            check_combined_judgement(combined('image-aesthetics', 70, 50), CODE, aes)   # code judged without it

    def test_schemas_are_new_so_checkpoints_cannot_cross(self):
        schemas = [j['config']['schema'] for j in JUDGES.values()]
        self.assertEqual(len(schemas), len(set(schemas)))


if __name__ == '__main__':
    unittest.main()
