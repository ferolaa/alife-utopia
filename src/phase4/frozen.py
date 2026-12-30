"""Read-only evidence adapter. A Phase 4 revision never becomes Phase 3 provenance."""
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import sqlite3

import numpy as np
import torch

from bc.artifacts import ROOT, check_provenance, digest, sha256
from bc.data import TEACHER, verify_dataset
from bc.training import PARAMETERS
from dagger.campaign import checkpoint_key, train_keys
from dagger.design import DATASET, DIAGNOSTIC, HELDOUT, ORIGINAL, Plan
from dagger.learning import fingerprint
from dagger.rollouts import Panel, selected_rows
from dagger.storage import Journal, restore, unpack
from v2.care_task import CareControl
from v2.evaluation import state_hash
from v2.models import Policy, Uniform
from .layouts import spatial
from .plan import NEURAL, config, require


def file_sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


@contextmanager
def historical(path, kind):
    cfg = config()
    path = path.resolve(strict=True)
    require(not any(path.with_name(path.name+s).exists() for s in ('-wal', '-journal', '-shm')),
            'historical journal must be closed')
    require(file_sha(path) == cfg[kind+'_sha256'], 'wrong historical database')
    db = sqlite3.connect(path.as_uri()+'?mode=ro&immutable=1', uri=True)
    try:
        log = Journal(db, path)
        manifest = log.meta('manifest')
        require(log.head == cfg[kind+'_head'] and digest(manifest) == cfg['phase3_manifest']
                and manifest['phase2']['git_commit'] == cfg['legacy_commit']
                and manifest['dataset'] == DATASET, 'historical identity mismatch')
        check_provenance(manifest['phase2'])
        require(all(sha256(ROOT/p) == v for p, v in manifest['sources'].items()),
                'legacy source mismatch')
        yield log
    finally:
        db.close()


@dataclass(frozen=True)
class Endpoint:
    actor: torch.nn.Module
    receipt: str
    weights: str
    aggregate: str
    heldout: float | None


def decode_endpoint(blob, meta, receipt, name):
    a, m, i = NEURAL[name]
    data = restore(blob)  # weights_only=True, CPU. Never construct or attach an optimizer.
    require(data['dataset'] == DATASET and data['aggregate'] == meta['aggregate']
            and data['config'] == dict(architecture=a, seed=i, shuffle_seed=1729)
            and data['interval'] == meta['interval'] == 40 and data['updates'] == 5720
            and data['presentations'] == 1456880 and meta['budget'] == Plan().budget(m, 40),
            'wrong endpoint provenance')
    policy = Policy(a, i)
    for k, t in policy.state_dict().items():
        incoming = data['policy'][k]
        require(incoming.shape == t.shape and incoming.dtype == t.dtype == torch.float32
                and torch.isfinite(incoming).all(), 'invalid policy tensor')
    policy.load_state_dict(data['policy'], strict=True)
    policy.eval().requires_grad_(False)
    weights = state_hash(policy)
    require(sum(p.numel() for p in policy.parameters()) == PARAMETERS[a] and
            meta['states'] == dict(weights=weights, adam=fingerprint(data['adam']),
                                   shuffle=fingerprint(data['rng']),
                                   order=fingerprint((data['permutation'], data['cursor']))),
            'endpoint state mismatch')
    return Endpoint(policy, receipt, weights, meta['aggregate'], meta['scores']['heldout']['all']['accuracy'])


def endpoint(log, name):
    if name in ('teacher', 'uniform'):
        policy = CareControl(TEACHER) if name == 'teacher' else Uniform()
        policy.eval()
        return Endpoint(policy, name, state_hash(policy), DATASET, None)
    a, m, i = NEURAL[name]
    key = checkpoint_key(a, i, m, 40)
    return decode_endpoint(log.read(key), log.meta(key), log.link(key), name)


def admitted(log, name, original):
    """Reconstruct membership from admitted rows only. No scoring or teacher calls."""
    if name not in NEURAL:
        return original
    a, m, i = NEURAL[name]
    plan = Plan()
    meta = log.meta(checkpoint_key(a, i, m, 40))
    parent, rounds = DATASET, []
    pool = set(original)
    for r in range(1, plan.budget(m, 40)['rounds']+1):
        raw, label = train_keys(a, i, m, r)
        history = log.meta(label)
        require(history['rollout'] == log.link(raw) and history['parent'] == parent
                and history['method'] == m and history['round'] == r, 'foreign admission')
        panel = Panel.decode(log.read(raw)).check(plan, r)
        sample = unpack(log.read(label))[0]
        rows = selected_rows(plan, r, panel, m, sample)
        parent = digest([parent, m, r, log.meta(raw)['policy'],
                         fingerprint((sample['index'].tobytes(), rows.x, rows.y)),
                         [w['initial_hash'] for w in panel.worlds]])
        rounds.append(dict(raw=raw, admission=label, link=log.link(label), aggregate=parent))
        pool.update(map(bytes, rows.x.numpy()))
    require(parent == meta['aggregate'] and rounds == meta['rounds'], 'training pool identity')
    return frozenset(pool)


def original_keys(data):
    verify_dataset(data, DATASET)
    with np.load(data/'train.npz', allow_pickle=False) as t:
        x = t['x']
    require(x.shape == (36422, 12) and x.dtype == np.float32, 'reference input shape')
    return frozenset(map(bytes, x))


def audit_inputs(data, train, diagnostic):
    """Check receipts only. Never evaluate a controller or initialize a world."""
    plan = Plan()
    plan.audit()
    _, meta = verify_dataset(data, DATASET)
    prior, identities = set(), {}

    def add(rows, seeds):
        require([w['world_seed'] for w in rows] == [s for s in seeds for _ in range(18)],
                'historical allocation drift')
        prior.update(spatial(w['initial_conditions']) for w in rows)

    for split, seeds in [('train', ORIGINAL), ('heldout', HELDOUT)]:
        add(meta['splits'][split]['worlds'], seeds)
    for r in range(1, 5):
        add(unpack(train.read(f'rollout/expert/{r}'))[1]['worlds'], plan.block(r))
    add(unpack(diagnostic.read('diagnostic/expert'))[1]['worlds'], DIAGNOSTIC)
    require(len(train.index) == 1913 and len(diagnostic.index) == 2205 and
            all(train.link(k) == diagnostic.link(k) for k in train.index), 'broken journal prefix')
    for name, (a, m, i) in NEURAL.items():
        key = checkpoint_key(a, i, m, 40)
        h = train.meta(key)
        require(h['budget'] == plan.budget(m, 40) and h['interval'] == 40, 'invalid budget')
        for mode in ('greedy', 'sampled'):
            d = diagnostic.meta(f'diagnostic/{key}/{mode}')
            require(d['origin'] == train.link(key) and d['controller'] == h['states']['weights']
                    and d['aggregate'] == h['aggregate'] and d['dataset'] == DATASET,
                    'endpoint reference mismatch')
        identities[name] = dict(receipt=train.link(key), weights=h['states']['weights'],
                                aggregate=h['aggregate'], adam=h['states']['adam'])
    return prior, identities
