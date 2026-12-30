"""Outcome-blind selection and isolated snapshot transforms on the native task."""
from collections import Counter
from dataclasses import asdict, dataclass, replace
from copy import deepcopy
import math

from bc.artifacts import digest
from v2.care_task import CareTask, CONDITIONS
from v2.environment import fingerprint
from .plan import DIRECTIONS, FIXTURES, POOL, SLOTS, check_seed, indices, priority, require

VECTORS = ((0, -1), (1, 0), (0, 1), (-1, 0))


def turn(point, side, k):
    x, y = point
    for _ in range(k % 4):
        x, y = side - 1 - y, x
    return x, y


def spatial(initial):
    # Same projection for historical JSON and live snapshots. Energy is deliberately absent.
    return digest([initial[k] for k in ('config', 'parent_position', 'pup_position',
                                        'food', 'feeders', 'nests')])


def rotate(world, k):
    def move(p):
        return turn(p, world.width, k)
    for name in ('food', 'feeders', 'nests', 'occupied_nests'):
        setattr(world, name, {move(p) for p in getattr(world, name)})
    for actor in world.agents:
        actor.x, actor.y = move((actor.x, actor.y))
        if actor.nest is not None:
            actor.nest = move(actor.nest)
    rebuild(world)


def rebuild(world):
    world._food_region_key = None
    world._food_region = set()
    world._occupancy = {}
    world._crowding = world._crowding_radius = None
    # Native collect rebuilds the occupancy immediately before sensing.


@dataclass
class Start:
    seed: int
    index: int
    arm: str
    cfg: object
    world: object
    fixture: bool

    @property
    def bearing(self):
        pup = self.world.agents[1]
        (fx, fy), = self.world.feeders
        return DIRECTIONS[VECTORS.index(((fx > pup.x)-(fx < pup.x), (fy > pup.y)-(fy < pup.y)))]

    @property
    def stratum(self):
        return self.bearing, self.cfg.width, self.cfg.wrap_edges, self.cfg.feeder_spread

    @property
    def condition(self):
        d = asdict(CONDITIONS[self.index])
        if self.arm == 'C1':
            d['parent_energy'] = 4.
        if self.arm == 'C2':
            d['food_distance'] = 7
        if self.arm == 'C3':
            d['parent_distance'] = 2
        return d

    def physical(self, k=0):
        w, c = self.world, self.cfg
        parent, pup = w.agents
        def point(x):
            return turn(x, w.width, k)
        return dict(config=dict(width=c.width, height=c.height, wrap_edges=c.wrap_edges,
                                feeder_spread=c.feeder_spread),
                    parent_position=point((parent.x, parent.y)), pup_position=point((pup.x, pup.y)),
                    food=sorted(map(point, w.food)), feeders=sorted(map(point, w.feeders)),
                    nests=sorted(map(point, w.nests)))

    def check(self):
        check_seed(self.seed, fixture=self.fixture)
        require(type(self.index) is int and self.index in indices(self.arm), 'bad start condition')
        w, c = self.world, self.cfg
        p, q = w.agents
        d = self.condition
        dx, dy = VECTORS[DIRECTIONS.index(self.bearing)]
        pos = lambda n: (q.x + dx*n, q.y + dy*n)
        require(c.width == c.height == w.width == w.height and c.width in (24, 32)
                and c.wrap_edges == w.wrap_edges and c.feeder_spread == w.feeder_spread
                and c.food_unlimited and w.food_unlimited and c.n_ticks == 100
                and c.n_food == len(w.food) == (1 if not c.feeder_spread or self.arm == 'C4' else 3)
                and w.nests == w.occupied_nests == {q.nest} == {pos(0)}
                and w.feeders == {pos(d['food_distance'] + c.feeder_spread)}
                and pos(d['food_distance']) in w.food and w.food <= w._food_squares()
                and all(0 <= x < c.width and 0 <= y < c.height for x, y in w.food | w.feeders)
                and (p.x, p.y) == pos(d['parent_distance']) and p.energy == d['parent_energy']
                and q.parent is p and p.dependents == [q] and p.children == 1
                and p.age == c.maturity_age and q.age == 0 and q.dependent_until == 60
                and q.energy == c.reproduce_cost and p.alive and q.alive, 'invalid initial state')
        return self

    def identity(self):
        self.check()
        w = self.world
        cfg = {k: ('infinity' if v == math.inf else v) for k, v in asdict(self.cfg).items()}
        actors = [(a.age, a.energy, a.lifespan, a.alive, a.children, a.nest,
                   a.dependent_until, a.neglect_ticks, a.neglect_suffered, a.impairment,
                   [w.agents.index(b) for b in a.dependents],
                   None if a.parent is None else w.agents.index(a.parent)) for a in w.agents]
        physical = self.physical()
        return dict(spatial=spatial(physical), legacy=fingerprint(w),
                    full=digest(['care-start-1', cfg, self.condition, physical, actors,
                                 sorted(w.occupied_nests), w.rng.getstate()]))

    def view(self, arm):
        require(self.arm == 'A' and self.index in indices(arm), 'nested or unmatched transform')
        new = replace(self, arm=arm, world=deepcopy(self.world))
        w = new.world
        p, q = w.agents
        dx, dy = VECTORS[DIRECTIONS.index(self.bearing)]
        if arm.startswith('B'):
            rotate(w, int(arm[1]))
        elif arm == 'C1':
            p.energy = 4.
        elif arm == 'C2':
            w.food = {(x+dx, y+dy) for x, y in w.food}
            w.feeders = {(x+dx, y+dy) for x, y in w.feeders}
        elif arm == 'C3':
            p.x, p.y = q.x+2*dx, q.y+2*dy
        elif arm == 'C4':
            require(self.cfg.feeder_spread == 1, 'patch shift requires spread one')
            d = self.condition['food_distance']
            w.food = {(q.x+dx*d, q.y+dy*d)}
            new.cfg = replace(self.cfg, n_food=1)
        rebuild(w)
        require(w.rng.getstate() == self.world.rng.getstate(), 'transform consumed randomness')
        return new.check()


def native(seed, index, *, fixture):
    check_seed(seed, fixture=fixture)
    require(type(index) is int and 0 <= index < 18, 'bad condition index')
    cfg, w, rng = CareTask().initialize(seed, CONDITIONS[index], 'technical')
    require(w.rng is rng, 'environment stream changed')
    return Start(seed, index, 'A', cfg, w, fixture).check()


def describe(seed, slot, first, *, fixture):
    """Evaluate metadata only. Relative class ignores wall clearance and absolute translation."""
    families = {}
    for i in range(18):
        start = first if i == 0 else native(seed, i, fixture=fixture)
        require(start.stratum == slot.stratum, 'geometry changed across conditions')
        for arm in slot.arms:
            if i in indices(arm):
                view = start if arm == 'A' else start.view(arm)
                families[f'{arm}/{i}'] = view.identity()
    k = -DIRECTIONS.index(first.bearing)
    aligned = first.physical(k)
    x, y = aligned['pup_position']
    pattern = sorted((u-x, v-y) for u, v in aligned['food'])
    return dict(seed=seed, slot=slot.number, stratum=list(first.stratum), families=families,
                relative=digest(pattern), orbit=min(spatial(first.physical(r)) for r in range(4)),
                nest=[x,y], clearance=[x,y,slot.side-1-x,slot.side-1-y])


def registry_summary(reg, prior, *, fixture):
    """Structural checks for a sealed registry. No candidate construction on readback."""
    require(type(fixture) is bool and reg['fixture'] is fixture and
            reg['prior'] == digest(sorted(prior)), 'wrong admission origin')
    ledger = reg['ledger']
    order = sorted(FIXTURES if fixture else POOL, key=priority)
    for r in ledger:
        check_seed(r['seed'], fixture=fixture)
        accepted = r['reason'] == 'accepted'
        require(type(r['anchor']) is bool and
                set(r) == {'seed', 'anchor', 'reason'} | ({'slot'} if accepted else set()) and
                (not accepted or type(r['slot']) is int and 0 <= r['slot'] < len(SLOTS)),
                'invalid admission entry')
    assigned = {r['seed'] for r in ledger if r['anchor'] and r['reason'] == 'accepted'}
    expected = [(s, True) for s in order] + [(s, False) for s in order if s not in assigned]
    require([(r['seed'], r['anchor']) for r in ledger] == expected and
            all(r['reason'] in ('quota', 'collision', 'accepted') for r in ledger),
            'invalid admission priority')
    rows = reg['bases']
    require(len(rows) == 64 and len({b['seed'] for b in rows}) == 64, 'incomplete seed allocation')
    used, full = set(prior), set()
    for slot, b in zip(SLOTS, rows, strict=True):
        check_seed(b['seed'], fixture=fixture)
        require(b['slot'] == slot.number and tuple(b['stratum']) == slot.stratum,
                'wrong stratum or slot')
        fam = b['families']
        require(set(fam) == {f'{a}/{i}' for a in slot.arms for i in indices(a)}, 'incomplete manifest')
        spatial_ids = {r['spatial'] for r in fam.values()}
        require(used.isdisjoint(spatial_ids), 'spatial collision')
        used.update(spatial_ids)
        full.update(r['full'] for r in fam.values())
    require(len(full) == 4800, 'duplicate full identity')
    for r in ledger:
        if r['reason'] == 'accepted':
            number = r['slot']
            require(SLOTS[number].anchor is r['anchor'] and rows[number]['seed'] == r['seed'],
                    'admission slot mismatch')
    for d in DIRECTIONS:
        patterns = {r['relative'] for r in rows if r['stratum'][0] == d and r['stratum'][3]}
        require(len(patterns) >= 2, 'insufficient patch diversity')
    require([r['seed'] for r in reg['ledger'] if r['reason'] == 'accepted'] ==
            [b['seed'] for b in sorted(rows, key=lambda b: (b['slot'] >= 32, priority(b['seed'])))],
            'admission ledger mismatch')
    return dict(full=len(full), spatial=len(used)-len(prior), orbits=len({b['orbit'] for b in rows}),
                relative_classes=dict(Counter(b['relative'] for b in rows)))


def validate_registry(reg, prior, *, fixture):
    """Replay the ordered ledger before sealing. Never take a rejection on trust."""
    summary = registry_summary(reg, prior, fixture=fixture)
    available = {(s.anchor, s.stratum): s for s in SLOTS}
    occupied = set(prior)
    for entry in reg['ledger']:
        seed, anchor = entry['seed'], entry['anchor']
        slot = None
        if any(s.anchor == anchor for s in available.values()):
            first = native(seed, 0, fixture=fixture)
            slot = available.get((anchor, first.stratum))
        if slot is None:
            require(entry['reason'] == 'quota', 'incorrect quota disposition')
            continue
        candidate = describe(seed, slot, first, fixture=fixture)
        signatures = {v['spatial'] for v in candidate['families'].values()}
        if occupied & signatures:
            require(entry['reason'] == 'collision', 'incorrect collision disposition')
            continue
        require(entry['reason'] == 'accepted' and entry['slot'] == slot.number,
                'skipped earliest eligible candidate')
        require(digest(candidate) == digest(reg['bases'][slot.number]), 'candidate identity drift')
        occupied.update(signatures)
        del available[anchor, slot.stratum]
    require(not available, 'incomplete admission replay')
    return summary


def admit(prior, *, fixture, ledger):
    require(type(fixture) is bool and not ledger, 'invalid screening mode')
    order = sorted(FIXTURES if fixture else POOL, key=priority)
    used, accepted, rows = set(prior), set(), {}
    for anchor in (True, False):
        pending = {s.stratum: s for s in SLOTS if s.anchor == anchor}
        for seed in order:
            if seed in accepted:
                continue
            entry = dict(seed=seed, anchor=anchor, reason='quota')
            ledger.append(entry)
            if not pending:
                continue
            first = native(seed, 0, fixture=fixture)
            slot = pending.get(first.stratum)
            if slot is None:
                continue
            b = describe(seed, slot, first, fixture=fixture)
            keys = {v['spatial'] for v in b['families'].values()}
            if not used.isdisjoint(keys):
                entry['reason'] = 'collision'
                continue
            used.update(keys)
            rows[slot.number] = b
            accepted.add(seed)
            del pending[first.stratum]
            entry.update(reason='accepted', slot=slot.number)
        require(not pending, 'quota shortfall, stop for blinded review')
    reg = dict(fixture=fixture, ledger=ledger, prior=digest(sorted(prior)),
               bases=[rows[i] for i in range(64)])
    reg['diversity'] = validate_registry(reg, prior, fixture=fixture)
    return reg
