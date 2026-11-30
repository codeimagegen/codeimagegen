"""T2I render gate: grpo/rendering.py (per-program isolation, infrastructure retries) with the T2I SFT
blank gate instead of its flat pixel std < 16. The T2I SFT data was filtered as near-constant
(per-channel spatial RMS std < 1.0); low-contrast but real T2I images (white cat on snow) must not be
penalised, and a uniform coloured canvas must be."""
import re

import numpy as np
from PIL import Image

from grpo.rendering import render_batch

BLANK_METRIC = 'spatial_rgb_rms_std_v2_near_constant'
BLANK_STD = 1.0
TECHNIQUES = ('canvas', 'svg', 'canvas+svg', 'dom')


def technique(program):
    """How a program draws, read from its source: a canvas context, SVG, both, or neither (plain DOM/CSS). An early bf16
    run went from 62% canvas (first 50 updates) to 4.5% (last 50), canvas failing more often (4.4% vs 1.6%)."""
    canvas = bool(re.search(r"getContext\(\s*['\"](?:2d|webgl2?)['\"]", program))
    svg = bool(re.search(r"<svg|createElementNS\([^)]*svg", program))
    return 'canvas+svg' if canvas and svg else 'canvas' if canvas else 'svg' if svg else 'dom'


def rms_std(path):
    pixels = np.asarray(Image.open(path).convert('RGB'), dtype=float)
    return float(np.sqrt(pixels.var(axis=(0, 1)).mean()))


def render_batch_t2i(texts, directory, blank_std=BLANK_STD, **kwargs):
    report = render_batch(texts, directory, blank_std=0., **kwargs)  # disable the flat-std gate; flat std >= 0 always passes
    for row in report['rows']:
        if row['status'] == 'ok':
            value = rms_std(row['image'])
            row.update(pixel_rms_std=value, status='ok' if value >= blank_std else 'blank')
    return report
