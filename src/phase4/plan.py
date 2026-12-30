"""Exact balanced schedule. No simulator entry points or outcome-dependent choices."""
from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
from itertools import product
import json

from bc.artifacts import ROOT, digest, sha256
from dagger.design import ADDITIONS, ARCHS, DATASET, DIAGNOSTIC, HELDOUT, METHODS, ORIGINAL
from v2.care_task import CONDITIONS, TASK_VERSION

CONFIG = ROOT / 'configs/phase4.json'
CONFIG_SHA = '511625a6a9fdb5ea924d44e8958b253d1231a90b73d791f4a44eca9142053b70'
POOL = range(9_003_000, 9_004_000)
FIXTURES = range(9_000_300, 9_001_000)
PRIOR = ORIGINAL + HELDOUT + ADDITIONS + DIAGNOSTIC
DIRECTIONS = ('N', 'E', 'S', 'W')
ARMS = ('A', 'B1', 'B2', 'B3', 'C1', 'C2', 'C3', 'C4')
CELLS = tuple(product(ARCHS, METHODS))
NEURAL = {f'{a}/{m}/{i}': (a, m, i) for a, m in CELLS for i in range(8)}
CONTROLLERS = ('teacher', 'uniform', *NEURAL)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def config():
    require(sha256(CONFIG) == CONFIG_SHA, 'unreviewed configuration')
    cfg = json.loads(CONFIG.read_text())
    require(cfg['task'] == TASK_VERSION and cfg['dataset'] == DATASET and
            tuple(cfg['architectures']) == ARCHS and tuple(cfg['methods']) == METHODS and
            list(product(*cfg['A'])) == [(c.food_distance, c.parent_energy, c.parent_distance)
                                         for c in CONDITIONS], 'historical task drift')
    require(len(set(PRIOR)) == len(PRIOR) == 94 and
            set(POOL).isdisjoint((*PRIOR, *FIXTURES)), 'split intersection')
    return cfg


def check_seed(seed, *, fixture):
    require(type(fixture) is bool and type(seed) is int and
            not 4_000_000 <= seed < 5_000_000 and
            seed in (FIXTURES if fixture else POOL), 'outside closed phase 4 allocation')


def priority(seed):
    return hashlib.sha256(f'P4-v1/{seed}'.encode('ascii')).hexdigest(), seed


def indices(arm):
    require(arm in ARMS, 'unknown arm')
    return tuple(i for i, c in enumerate(CONDITIONS)
                 if (arm != 'C1' or c.parent_energy == 6)
                 and (arm != 'C2' or c.food_distance == 6)
                 and (arm != 'C3' or c.parent_distance == 0))


@dataclass(frozen=True)
class Slot:
    number: int
    anchor: bool
    spread: int
    bearing: str
    side: int
    wrap: bool

    @property
    def stratum(self):
        return self.bearing, self.side, self.wrap, self.spread

    @property
    def arms(self):
        return tuple(a for a in ARMS if (not a.startswith('B') or self.anchor)
                     and (a != 'C4' or self.spread))


# Consecutive groups of eight share spread and anchor status. A stratum's
# anchor and native-only slots differ by 32, never by a new condition.
SLOTS = tuple(Slot(i, *s) for i, s in enumerate(product(
    (True, False), (0, 1), DIRECTIONS, (24, 32), (False, True))))


@dataclass(frozen=True)
class Panel:
    block: int
    arm: str
    controller: str

    @property
    def key(self):
        return f'{self.block}/{self.arm}/{self.controller}'

    @property
    def pairs(self):
        return tuple(product(range(8*self.block, 8*self.block+8), indices(self.arm)))


def schedule(block):
    require(type(block) is int and 0 <= block < 8, 'invalid block')
    return tuple(Panel(block, arm, name) for arm in SLOTS[8*block].arms for name in CONTROLLERS)


def sources():
    paths = [CONFIG, ROOT/'experiments/phase4.py', *sorted((ROOT/'src/phase4').glob('*.py'))]
    return {str(p.relative_to(ROOT)): sha256(p) for p in paths}


def allocation():
    cfg = config()
    panels = [p for block in range(8) for p in schedule(block)]
    counts = Counter(p.arm for p in panels)
    sizes = Counter()
    unique = set()
    for p in panels:
        sizes[p.arm] += len(p.pairs)
        for s, i in p.pairs:
            require(p.arm in SLOTS[s].arms, 'ineligible view')
            unique.add((s, p.arm, i, p.controller))
    require(len(unique) == sum(sizes.values()) == 240_000 and
            len(set(panels)) == len(panels) == 2400 and
            {a: [counts[a], sizes[a]] for a in ARMS} == cfg['counts'], 'invalid schedule')
    return dict(config=cfg, source=sources(), slots=[asdict(s) for s in SLOTS],
                native_conditions=[asdict(c) for c in CONDITIONS],
                source_indices={a: indices(a) for a in ARMS},
                priority_order=sorted(POOL, key=priority),
                panels=[dict(key=p.key, slots=list(range(p.block*8, p.block*8+8)),
                             arm=p.arm, controller=p.controller, families=len(p.pairs),
                             reference=f'{p.block}/A/{p.controller}') for p in panels],
                binding='Unbound until blinded admission. B0 and C references are slices of A.')


def plan_id():
    return digest(allocation())
