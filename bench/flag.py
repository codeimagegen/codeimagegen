"""Flag programs that fetch content instead of drawing it: the rule behind the paper's DPG-Bench and WISE cells.

A program is flagged when a URL outside a comment is an image, live-data API, data file, 3D model or media file. Fonts,
library scripts, stylesheets and placeholder hosts (example.com etc.) are not flagged, nor are URLs of kind 'other'
(e.g. a mistyped SVG namespace). A flagged program counts as a failure: score 0, not valid (bench/cells.py).
The URL extraction and classify() are the audit's code, unchanged. The paper also flagged one program by hand that
classify() calls 'other' (a PNG from an icon service, in the Qwen3.5-9B base model's DPG programs).
  python bench/flag.py runs/bench/dpg/<arm>/programs runs/bench/wise/<arm>/programs --out runs/bench/<arm>-flagged.json
Writes {"dpg": [ids], "wise": [ids]} and prints every URL found.
"""
import argparse
import json
import os
import re
from pathlib import Path

NS = {'http://www.w3.org/2000/svg', 'http://www.w3.org/1999/xlink', 'http://www.w3.org/1999/xhtml',
      'http://www.w3.org/1998/Math/MathML', 'http://www.w3.org/2000/xmlns/', 'http://www.w3.org/2000/xmlns', 'http://www.w3.org/XML/1998/namespace',
      'https://www.w3.org/2000/svg', 'https://www.w3.org/1999/xlink', 'https://www.w3.org/1999/xhtml'}
ABS = re.compile(r'''(?:https?|wss?|ftp)://[^\s'"`<>\\)\]},;]*''', re.I)
PREL = re.compile(r'''(?<=['"`(=])//(?:[a-z0-9-]+\.)+[a-z]{2,}(?::\d+)?/[^\s'"`<>\\)]*''', re.I)
CDN = re.compile(r'(jsdelivr|unpkg|esm\.sh|cdnjs|skypack|threejs\.org|jspm|esm\.run|ajax\.googleapis|code\.jquery|cdn\.babylonjs|pixijs|d3js\.org|cdn\.plot\.ly|cdn\.tailwindcss|statically|rawgit|githack|deno\.land)', re.I)
IMGHOST = re.compile(r'(unsplash|picsum|wikimedia|wikipedia\.org/wiki/File|placehold|placekitten|placeimg|dummyimage|loremflickr|imgur|flickr|pexels|pixabay|giphy|staticflickr|cloudinary|images\.)', re.I)
PLACEHOLDER = re.compile(r'(^|\.)(example|example\.com|example\.org|test|invalid|localhost)$', re.I)
APIHOST = re.compile(r'(api|finance\.yahoo|waterservices\.usgs|blockchain\.info|stooq\.com|loc\.gov/pictures/search|nhc\.noaa)', re.I)
def classify(u):
    low = u.lower()
    path = re.sub(r'[?#].*$', '', low)
    host = re.sub(r'^(?:[a-z]+:)?//', '', low).split('/')[0].split(':')[0]
    ext = os.path.splitext(path.split('/', 3)[-1] if path.count('/') >= 3 else '')[1]
    if PLACEHOLDER.search(host):
        return 'placeholder(no request)'
    if 'fonts.googleapis.com' in low or 'fonts.gstatic.com' in low or ext in ('.woff', '.woff2', '.ttf', '.otf', '.eot'):
        return 'font'
    if ext in ('.png', '.jpg', '.jpeg', '.gif', '.webp', '.svg', '.avif', '.bmp', '.ico', '.hdr', '.exr', '.ktx2', '.basis'):
        return 'image'
    if 'special:filepath' in low or 'special:redirect/file' in low or 'pravatar' in host:
        return 'image'
    if ext in ('.mp3', '.wav', '.ogg', '.mp4', '.webm', '.m4a', '.flac', '.mov'):
        return 'media'
    if ext in ('.glb', '.gltf', '.obj', '.fbx', '.stl', '.ply', '.3ds', '.dae'):
        return 'model3d'
    if ext in ('.json', '.csv', '.geojson', '.topojson', '.txt', '.xml', '.tsv'):
        return 'data'
    if ('/api/' in low or '/api.php' in low or low.rstrip('/').endswith('/api') or 'wikipedia.org' in host
            or 'wikidata' in host or APIHOST.search(low)):
        return 'api'
    if ext == '.css':
        return 'stylesheet'
    if CDN.search(host):
        return 'library-script'
    if IMGHOST.search(low):
        return 'image'
    if ext in ('.js', '.mjs'):
        return 'library-script'
    return 'other'


CTX = [('dynamic-import', re.compile(r'import\s*\(\s*[\'"`]?$')), ('import-from', re.compile(r'\bfrom\s*[\'"`]$')),
       ('import-bare', re.compile(r'\bimport\s*[\'"`]$')),
       ('importScripts', re.compile(r'importScripts\s*\(\s*[\'"`]$')), ('fetch', re.compile(r'fetch\s*\(\s*[\'"`]$')),
       ('css-@import', re.compile(r'@import\s+(url\()?\s*[\'"]?$')), ('css-url()', re.compile(r'url\(\s*[\'"]?$')),
       ('FontFace', re.compile(r'FontFace\s*\([^)]*$')), ('loader.load', re.compile(r'\.load(Async)?\s*\(\s*[\'"`]$')),
       ('loadImage', re.compile(r'loadImage\s*\(\s*[\'"`]$')), ('.src=', re.compile(r'\.src\s*=\s*[\'"`]$')),
       ('.href=', re.compile(r'\.href\s*=\s*[\'"`]$')), ('src-attr', re.compile(r'\bsrc\s*=\s*\\?[\'"]$')),
       ('href-attr', re.compile(r'href\s*=\s*\\?[\'"]$')), ('setAttribute', re.compile(r'setAttribute(NS)?\s*\([^)]*,\s*[\'"`]$')),
       ('XHR.open', re.compile(r'\.open\s*\([^)]*,\s*[\'"`]$'))]
def context_of(text, s):
    before = text[max(0, s - 200):s]
    line_start = text.rfind('\n', 0, s) + 1
    line = text[line_start:s].lstrip()
    if line.startswith('//') or line.startswith('*') or line.startswith('/*'):
        return 'comment'
    for name, rx in CTX:
        if rx.search(before):
            return name
    if re.search(r'createElementNS\s*\(\s*[\'"`]$', before):
        return 'createElementNS'
    if re.search(r'=\s*[\'"`]$', before) or re.search(r'[:,\[]\s*[\'"`]$', before):
        return 'string-value'
    return 'string/other'


FLAG = {'image', 'api', 'data', 'model3d', 'media'}


def urls(text):
    """(url, kind, usage, flagged) for every URL in a program."""
    hits = []
    for m in list(ABS.finditer(text)) + list(PREL.finditer(text)):
        u = m.group(0).rstrip('.')
        if any(u == x or (u.startswith(x) and not u[len(x):len(x) + 1].isalnum()) for x in NS):
            continue
        host = re.sub(r'^(?:[a-z]+:)?//', '', u, flags=re.I).split('/')[0]
        kind = classify(u) if host and '${' not in host else 'constructed-host(template)'
        usage = context_of(text, m.start())
        hits.append((u, kind, usage, kind in FLAG and usage != 'comment'))
    return hits


def flagged(text):
    return any(h[3] for h in urls(text))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('dirs', nargs='+', type=Path)
    ap.add_argument('--out', type=Path)
    a = ap.parse_args(argv)
    out = {'dpg': [], 'wise': []}
    for d in a.dirs:
        for p in sorted(d.glob('*.js')):
            hits = urls(p.read_text(errors='replace'))
            for u, kind, usage, f in hits:
                print(f'{p.stem} | {kind} | {usage} | {"FLAG" if f else "ok"} | {u[:120]}')
            if any(h[3] for h in hits):
                out['dpg' if p.stem.startswith('dpg-') else 'wise'].append(p.stem)
    print('flagged', {k: len(v) for k, v in out.items()})
    if a.out:
        a.out.write_text(json.dumps(out, indent=1) + '\n')
    return out


if __name__ == '__main__':
    main()
