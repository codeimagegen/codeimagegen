"""Portable full-checkpoint integrity checks; stdlib only (runs on Python 3.6 too).

A receipt (CHECKPOINT_COMPLETE.json) records every file's size and sha256, the training data's hash and the world size
the checkpoint was written with (one rng_state_<rank>.pth per rank). Version 1 receipts always said world_size 4,
whatever the run used, so their world size is not compared on resume.
"""
import hashlib
import json
import time
from pathlib import Path

RECEIPT_VERSION = 2
STATE_FILES = ['adapter_model.safetensors', 'adapter_config.json', 'optimizer.bin', 'scheduler.pt',
               'pytorch_model_fsdp.bin', 'trainer_state.json']


def required(world_size):
    """The files a complete checkpoint of a run on world_size ranks has."""
    return STATE_FILES + ['rng_state_%d.pth' % i for i in range(world_size)]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def write_receipt(directory, data_hash, recipe=None, world_size=4):
    p = Path(directory)
    if any(not (p / f).is_file() for f in required(world_size)):
        raise ValueError('Incomplete checkpoint: ' + str(p))
    step = json.loads((p / 'trainer_state.json').read_text())['global_step']
    if p.name != 'checkpoint-%d' % step:
        raise ValueError('Checkpoint step/path mismatch')
    files = {f.name: {'size': f.stat().st_size, 'sha256': sha(f)}
             for f in p.iterdir()
             if f.is_file() and f.name != 'CHECKPOINT_COMPLETE.json' and not f.name.endswith('.tmp')}
    r = {'version': RECEIPT_VERSION, 'global_step': step, 'training_data_sha256': data_hash, 'world_size': world_size,
         'files': files, 'recipe': recipe or {}, 'created_at': time.time()}
    atomic_json(p / 'CHECKPOINT_COMPLETE.json', r)
    return r


def check_world_size(receipt, world_size):
    """Raise if a version 2+ receipt was written on a different number of ranks than world_size."""
    if world_size is not None and receipt.get('version', 1) >= 2 and receipt.get('world_size') != world_size:
        raise ValueError('Checkpoint world-size mismatch: written on %s ranks, resuming on %s'
                         % (receipt.get('world_size'), world_size))


def verify_checkpoint(directory, data_hash, world_size=None):
    p = Path(directory)
    r = json.loads((p / 'CHECKPOINT_COMPLETE.json').read_text())
    if r['training_data_sha256'] != data_hash:
        raise ValueError('Checkpoint training-data mismatch')
    check_world_size(r, world_size)
    if any(f not in r['files'] for f in required(r.get('world_size', 4))):
        raise ValueError('Incomplete receipt')
    for name, expected in r['files'].items():
        if Path(name).name != name:
            raise ValueError('Unsafe checkpoint filename')
        f = p / name
        if not f.is_file() or f.stat().st_size != expected['size'] or sha(f) != expected['sha256']:
            raise ValueError('Checkpoint hash mismatch: ' + str(f))
    if json.loads((p / 'trainer_state.json').read_text())['global_step'] != r['global_step']:
        raise ValueError('Trainer state/receipt mismatch')
    return r


def latest_verified(root, data_hash, world_size=None):
    candidates = sorted([p for p in Path(root).glob('checkpoint-*') if p.is_dir() and p.name.split('-')[-1].isdigit()],
                        key=lambda p: int(p.name.split('-')[-1]), reverse=True)
    for p in candidates:
        try:
            verify_checkpoint(p, data_hash, world_size)
            return p
        except (ValueError, OSError, KeyError):
            continue
    return None
