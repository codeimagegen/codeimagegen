"""grpo.blank fires on empty renders and does NOT fire on faint real drawings (both directions; AGENTS.md)."""
import unittest
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from grpo.blank import usable, _components_kept


def img(a):
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def drawing(bg, fg, kind):
    im = Image.new('RGB', (512, 512), bg); d = ImageDraw.Draw(im)
    if kind == 'swab':
        d.line((150, 380, 390, 180), fill=(232, 231, 228), width=10)
        d.line((140, 360, 380, 160), fill=fg, width=7); d.ellipse((118, 342, 166, 380), fill=fg); d.ellipse((356, 140, 404, 178), fill=fg)
    else:
        d.ellipse((216, 216, 296, 296), fill=fg)
        for a in range(8):
            t = a * np.pi / 4; d.line((256, 256, 256 + 150 * np.cos(t), 256 + 150 * np.sin(t)), fill=fg, width=3)
    return im.filter(ImageFilter.GaussianBlur(0.8))


class Blank(unittest.TestCase):
    def test_empty_renders_are_rejected(self):
        rng = np.random.default_rng(0); yy, xx = np.mgrid[0:512, 0:512]
        for name, a in {'white': np.full((512, 512, 3), 255.), 'black': np.zeros((512, 512, 3)),
                        'vignette': 40 - 30 * np.hypot(xx - 256, yy - 256)[..., None].repeat(3, 2) / 362,
                        'fine noise': 30 + rng.normal(0, 2.5, (512, 512, 3)), 'gradient': np.dstack([xx / 2] * 3) * .06 + 200}.items():
            self.assertFalse(usable(img(a))[0], name)

    def test_faint_real_drawings_are_kept(self):
        for name, im in {'white swab on white': drawing((245, 244, 240), (225, 228, 232), 'swab'),
                         'black spider on near-black': drawing((22, 22, 24), (6, 6, 6), 'spider')}.items():
            ok, std = usable(im)
            self.assertLess(std, 16, f'{name}: must be a case the old gate rejected')
            self.assertTrue(ok, name)

    def test_old_gate_kept_images_stay_kept_and_zero_threshold_accepts(self):
        self.assertTrue(usable(drawing((255, 255, 255), (0, 0, 0), 'spider'))[0])
        self.assertTrue(usable(img(np.zeros((512, 512, 3))), threshold=0.)[0], 'T2I passes threshold 0')

    def test_components(self):
        m = np.zeros((20, 20), bool); m[2, 2:12] = True; m[15, 15] = True
        self.assertEqual(_components_kept(m, 5), 10); self.assertEqual(_components_kept(m, 1), 11)


if __name__ == '__main__':
    unittest.main()
