"""Closed allocations and shared deterministic schedules. No world construction."""
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

import numpy as np
import torch

from bc import data
from bc.artifacts import ROOT, provenance, sha256
from bc.training import BATCH_SIZE, EPOCHS, LEARNING_RATE, PARAMETERS
from v2.care_task import CONDITIONS, checked_seed

DATASET = 'cb5a03698b04c6bab7922a1f48480894733f4c51a70b5d0c2e2a1006a9546b77'
METHODS = ('fixed', 'matched', 'dagger')
ARCHS = ('original', 'deep')
ROUNDS, INTERVALS, QUOTA = 4, 8, 20
SHUFFLE, OFFSETS = 1729, 271828
ORIGINAL = tuple(range(9_002_000, 9_002_016))
HELDOUT = tuple(range(9_004_000, 9_004_006))
DIAGNOSTIC = tuple(range(9_006_000, 9_006_008))
ADDITIONS = tuple(range(9_008_000, 9_008_064))


@dataclass(frozen=True)
class Plan:
    """Only the public CLI can start a study. Tests use an isolated small crossing."""
    fixture: bool = False

    @property
    def size(self):
        return 61 if self.fixture else 36_422

    @property
    def seeds(self):
        return tuple(range(2 if self.fixture else 8))

    @property
    def batches(self):
        full, tail = divmod(self.size, BATCH_SIZE)
        return (BATCH_SIZE,) * full + ((tail,) if tail else ())

    @property
    def conditions(self):
        return (CONDITIONS[1], CONDITIONS[-2]) if self.fixture else CONDITIONS

    @property
    def diagnostic(self):
        return (9_000_221, 9_000_222) if self.fixture else DIAGNOSTIC

    def block(self, r):
        if type(r) is not int or not 1 <= r <= ROUNDS:
            raise ValueError('invalid training round')
        return (9_000_210 + r,) if self.fixture else ADDITIONS[16*(r-1):16*r]

    def audit(self):
        fixed = dict(train=ORIGINAL, heldout=HELDOUT, diagnostic=DIAGNOSTIC)
        if data.SEEDS != fixed or data.CONDITIONS != CONDITIONS:
            raise ValueError('unexpected Phase 2 allocation')
        if [(c.food_distance, c.parent_energy, c.parent_distance) for c in CONDITIONS] != list(
                product((4, 6, 8), (6, 12, 20), (0, 4))):
            raise ValueError('unexpected factorial order')
        blocks = [self.block(r) for r in range(1, 5)]
        extra = tuple(s for block in blocks for s in block)
        expected = tuple(range(9_000_211, 9_000_215)) if self.fixture else tuple(range(9_008_000, 9_008_064))
        if extra != expected or any(len(block) != len(extra)//4 for block in blocks):
            raise ValueError('wrong training allocation')
        seeds = ORIGINAL + HELDOUT + DIAGNOSTIC + extra + (self.diagnostic if self.fixture else ())
        if len(seeds) != len(set(seeds)) or any(type(s) is not int for s in seeds):
            raise ValueError('overlapping seed blocks')
        for seed in seeds:
            checked_seed(seed, 'technical')
        if (BATCH_SIZE, EPOCHS, LEARNING_RATE, PARAMETERS) != (
                256, 40, .003, {'original': 234, 'deep': 5382}):
            raise ValueError('baseline recipe drift')
        return dict(training_blocks=blocks, diagnostic=self.diagnostic,
                    conditions=[asdict(c) for c in self.conditions], fixture=self.fixture)

    def panel(self, r):
        self.audit()
        block = self.diagnostic if r == 'diagnostic' else self.block(r)
        return list(product(block, self.conditions))

    def offsets(self, r):
        n = len(self.panel(r))
        generator = torch.Generator().manual_seed(OFFSETS)
        return torch.rand((4, n), dtype=torch.float64, generator=generator)[r-1].numpy()

    @property
    def increment(self):
        return len(self.block(1))*len(self.conditions)*QUOTA

    def budget(self, method, interval):
        if method not in METHODS or not 0 <= interval <= EPOCHS:
            raise ValueError('invalid method or interval')
        rounds = 0 if method == 'fixed' else max(0, (interval-1)//INTERVALS)
        return dict(original_labels=self.size, additional_labels=rounds*self.increment,
                    aggregate_rows=self.size + rounds*self.increment, rounds=rounds,
                    updates=interval*len(self.batches), presentations=interval*self.size)

    def pairs(self):
        return product(ARCHS, self.seeds)


def source_manifest(plan, identity):
    files = sorted((ROOT/'src/dagger').glob('*.py')) + [ROOT/'experiments/dagger.py']
    return dict(schema='dagger-1', phase2=provenance(), dataset=identity,
                sources={str(p.relative_to(ROOT)): sha256(p) for p in files},
                allocation=plan.audit(), methods=METHODS, architectures=ARCHS,
                initializations=plan.seeds, batches=plan.batches, shuffle=SHUFFLE,
                quota=QUOTA, offset_seed=OFFSETS, intervals=INTERVALS, lr=LEARNING_RATE,
                offsets=[plan.offsets(r).tolist() for r in range(1, 5)])


@dataclass(frozen=True)
class Rows:
    x: torch.Tensor
    y: torch.Tensor

    def __post_init__(self):
        if (self.x.dtype != torch.float32 or self.x.shape != (len(self.y), 12)
                or self.y.dtype != torch.long or self.y.ndim != 1 or not len(self.y)
                or not torch.isfinite(self.x).all() or not ((0 <= self.y) & (self.y < 6)).all()):
            raise ValueError('invalid observation or label')

    def append(self, other):
        return Rows(torch.cat((self.x, other.x)), torch.cat((self.y, other.y)))


def initial_data(directory):
    """Bind to both archived NPZ hashes and the exact source/runtime-specific identity."""
    Plan().audit()
    _, manifest = data.verify_dataset(directory, DATASET)
    splits = []
    for name, size, seeds in [('train', 36_422, ORIGINAL), ('heldout', 13_348, HELDOUT)]:
        worlds = manifest['splits'][name]['worlds']
        if [(w['world_seed'], w['condition']) for w in worlds] != [
                (s, asdict(c)) for s, c in product(seeds, CONDITIONS)]:
            raise ValueError('unexpected initial panel')
        with np.load(Path(directory)/f'{name}.npz', allow_pickle=False) as a:
            rows = Rows(torch.from_numpy(a['x']), torch.from_numpy(a['y']))
        if len(rows.y) != size:
            raise ValueError('unexpected split size')
        splits.append(rows)
    return tuple(splits)
