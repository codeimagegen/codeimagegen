"""Is a render empty? The evaluation renderer flags blank images with this gate (the GRPO reward uses grpo.t2i.rendering).

A plain gate is pixel std < 16. It also rejects correct dark-on-dark and white-on-white
drawings: of 112 images it rejected, labelled by eye, 64 were real (black widows, swabs, diapers, plastic bags, rifles). A render is now empty only if its std is below the threshold AND it has almost no
connected edge structure, so every image the old gate kept is still kept. Still rejected: 40 of the 48 labelled empty
frames (the misses are grainy textures and white frames with specks). Known limit: a thin line with no shading counts
as empty. Pure numpy (the training venv has no scipy). T2I is unaffected: it gates on near-constant images
(grpo/t2i/rendering.py) and calls render_batch with threshold 0.
"""
import numpy as np
from PIL import Image, ImageFilter

MIN_STRUCTURE = 0.008   # share of pixels on connected edge shapes; chosen on the labelled sample


def _components_kept(mask, min_size):
    """Pixels of mask that belong to an 8-connected component of at least min_size pixels."""
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return 0
    w = mask.shape[1]
    alive = set((ys * w + xs).tolist())
    kept = 0
    while alive:
        stack = [alive.pop()]; size = 0
        while stack:
            p = stack.pop(); size += 1
            y, x = divmod(p, w)
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    q = (y + dy) * w + (x + dx)
                    if (dy or dx) and 0 <= x + dx < w and q in alive:
                        alive.remove(q); stack.append(q)
        if size >= min_size:
            kept += size
    return kept


def structure(image, blur=1.0, edge=4.0, min_component=60):
    """Share of pixels on edges belonging to a connected edge shape of >= min_component pixels (at 512x512)."""
    im = image if isinstance(image, Image.Image) else Image.open(image)
    g = np.asarray(im.convert('L').resize((512, 512)).filter(ImageFilter.GaussianBlur(blur)), dtype=np.float32)
    mag = np.zeros_like(g)
    mag[:-1, :-1] = np.abs(np.diff(g, axis=1))[:-1, :] + np.abs(np.diff(g, axis=0))[:, :-1]
    return _components_kept(mag > edge, min_component) / g.size


def usable(image, threshold=16.):
    """(usable, pixel std). Usable unless std < threshold and there is no connected structure; threshold <= 0 accepts all."""
    im = image if isinstance(image, Image.Image) else Image.open(image)
    value = float(np.asarray(im.convert('RGB'), dtype=float).std())
    return (value >= threshold or threshold <= 0 or structure(im) >= MIN_STRUCTURE), value
