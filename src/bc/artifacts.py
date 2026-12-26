"""Evidence boundaries shared by collection, fitting and frozen deployment."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

import torch

from v2.care_task import TASK_VERSION
from v2.evaluation import state_hash
from v2.experiment import provenance as foundation_provenance

ROOT = Path(__file__).resolve().parents[2]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def provenance():
    info = foundation_provenance()
    sources = {f'src/{k}': v for k, v in info['source_sha256'].items()}
    for path in [*sorted((ROOT/'src/bc').glob('*.py')), ROOT/'experiments/behavioral_cloning.py']:
        sources[str(path.relative_to(ROOT))] = sha256(path)
    return dict(info, source_sha256=sources, task=TASK_VERSION, schema='bc-1')


def check_provenance(saved):
    current = provenance()
    # A docs-only commit need not invalidate an otherwise identical build.
    for key in current.keys() - {'git_commit'}:
        if saved.get(key) != current[key]:
            raise ValueError(f'BC source/runtime mismatch: {key}')


def new_output(path):
    path = Path(path).resolve()
    if path == ROOT or ROOT in path.parents:
        raise ValueError('BC output must be outside the checkout')
    path.mkdir(parents=True, exist_ok=False)
    return path


def write_json(path, data):
    with path.open('x', encoding='utf8') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write('\n')


@contextmanager
def frozen(policy):
    before, mode = state_hash(policy), policy.training
    try:
        policy.eval()
        with torch.no_grad():
            yield before
    finally:
        policy.train(mode)
        if state_hash(policy) != before:
            raise RuntimeError('frozen inference changed the policy')
