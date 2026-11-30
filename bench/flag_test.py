"""Tests for bench/flag.py: fetched content is flagged, drawing code and the libraries it may load are not.

  python -m unittest bench/flag_test.py
"""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import flag as F  # noqa: E402

FETCHES = {
    'photo': "const img = await loadImage('https://images.unsplash.com/photo-1.jpg');",
    'png by src': "img.src = 'https://example.org.cdn.net/cat.png';",
    'api': "const r = await fetch('https://api.weather.gov/points/1,2');",
    'data file': "const d = await fetch('https://raw.githubusercontent.com/x/y/main/world.geojson');",
    '3d model': "loader.load('https://threejs.org/examples/models/gltf/Duck.glb', g => scene.add(g.scene));",
    'media': "const a = new Audio('https://cdn.freesound.org/a.mp3');",
    'wikipedia': "fetch('https://en.wikipedia.org/w/index.php?title=X')",
}
LEGITIMATE = {
    'canvas only': "async function render(stage) { const c = document.createElement('canvas'); stage.append(c); }",
    'svg namespace': "document.createElementNS('http://www.w3.org/2000/svg', 'svg');",
    'library script': "await import('https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js');",
    'stylesheet': "link.href = 'https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/all.min.css';",
    'google font': "@import url('https://fonts.googleapis.com/css2?family=Roboto');",
    'font file': "new FontFace('X', 'url(https://fonts.gstatic.com/s/roboto/v30/x.woff2)');",
    'photo in a comment': "// reference: https://images.unsplash.com/photo-1.jpg\nconst c = 1;",
    'placeholder host': "const u = 'https://example.com/cat.png';",
    'mistyped namespace': "document.createElementNS('http://www.w3.org/200/svg', 'svg');",
    'templated host': "const u = `https://${host}/x.png`;",
}


class Flag(unittest.TestCase):
    def test_fetches_are_flagged(self):
        for name, code in FETCHES.items():
            self.assertTrue(F.flagged(code), name)

    def test_legitimate_programs_are_not_flagged(self):
        for name, code in LEGITIMATE.items():
            self.assertFalse(F.flagged(code), f'{name}: {F.urls(code)}')

    def test_cli_sorts_flags_by_benchmark(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / 'dpg-0001-00.js').write_text(FETCHES['photo'])
            (d / 'dpg-0002-00.js').write_text(LEGITIMATE['canvas only'])
            (d / 'wise-0003-00.js').write_text(FETCHES['api'])
            with contextlib.redirect_stdout(io.StringIO()):
                out = F.main([str(d), '--out', str(d / 'flags.json')])
            self.assertEqual(out, {'dpg': ['dpg-0001-00'], 'wise': ['wise-0003-00']})
            self.assertEqual(json.loads((d / 'flags.json').read_text()), out)


if __name__ == '__main__':
    unittest.main()
