from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT)]

from phase4.plan import FIXTURES
from v2.care_task import CareTask


@pytest.fixture(autouse=True)
def technical_only(monkeypatch):
    initialize = CareTask.initialize

    def guard(self, seed, condition, split):
        assert type(seed) is int and seed in FIXTURES and split == 'technical'
        return initialize(self, seed, condition, split)
    monkeypatch.setattr(CareTask, 'initialize', guard)
    before = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(before)

from collections import Counter
from copy import deepcopy
import hashlib
from itertools import product

from experiments.phase4 import parser
from phase4 import layouts, plan
from phase4.layouts import native, rotate, turn, spatial, validate_registry
from phase4.scoring import rotate_x, CW, probes
from v2.care_task import CareControl
from world import World


def test_schedule_is_full_cartesian_and_blind(monkeypatch):
    monkeypatch.setattr(CareTask, 'initialize', lambda *a: pytest.fail('plan created a world'))
    doc = plan.allocation()
    assert doc['priority_order'] == sorted(range(9003000,9004000),
        key=lambda i: hashlib.sha256(('P4-v1/'+str(i)).encode()).hexdigest())
    assert len(doc['panels']) == len({p['key'] for p in doc['panels']}) == 2400
    seen = Counter()
    for p in doc['panels']:
        for s in p['slots']:
            for i in doc['source_indices'][p['arm']]:
                seen[s, p['arm'], i, p['controller']] += 1
                assert p['reference'] == p['key'].replace('/'+p['arm']+'/', '/A/')
    assert len(seen) == 240000 and max(seen.values()) == 1
    assert Counter(x[1] for x in seen) == dict(A=57600, B1=28800, B2=28800, B3=28800,
                                              C1=19200, C2=19200, C3=28800, C4=28800)
    for s, a, i, name in seen:
        assert seen[s, 'A', i, name] == 1
        d, e, p = list(product((4,6,8),(6,12,20),(0,4)))[i]
        assert a != 'C1' or e == 6
        assert a != 'C2' or d == 6
        assert a != 'C3' or p == 0
        assert a != 'C4' or plan.SLOTS[s].spread == 1
        assert not a.startswith('B') or plan.SLOTS[s].anchor
    assert set(Counter(s.stratum for s in plan.SLOTS).values()) == {2}
    assert len({s.stratum for s in plan.SLOTS if s.anchor}) == 32


@pytest.mark.parametrize('bad', [4000000,4500000,4999999,3000300,2100000,9002000,9004000,
                                 9006000,9008000,9002999,9003999., True, '9003000', None, -1])
def test_splits_before_constructor(monkeypatch, bad):
    monkeypatch.setattr(CareTask, 'initialize', lambda *a: pytest.fail('constructor'))
    for mode in (False, True):
        with pytest.raises(ValueError):
            native(bad, 0, fixture=mode)


def test_no_study_fixture_mix_or_cli_override():
    with pytest.raises(ValueError):
        native(9003000, 0, fixture=True)
    with pytest.raises(ValueError):
        native(9000300, 0, fixture=False)
    with pytest.raises(ValueError):
        native(9000300, True, fixture=True)
    with pytest.raises(SystemExit):
        parser().parse_args(['plan','--out','somewhere','--seed','4000000'])
    with pytest.raises(SystemExit):
        parser().parse_args(['admit'])


@pytest.mark.parametrize('seed', [9000300,9000302,9000315,9000317])
def test_physical_rotations(seed):
    s = native(seed, 6, fixture=True)
    h = s.identity()
    for k in range(1,4):
        v = s.view(f'B{k}')
        assert v.physical() == s.physical(k)
        assert v.world.rng.getstate() == s.world.rng.getstate()
        assert v.world.occupied_nests == v.world.nests
        assert v.world.agents[1].parent is v.world.agents[0]
        rotate(v.world, 4-k)
        assert v.identity() == h
    assert s.identity() == h
    assert h['spatial'] == native(seed, 8, fixture=True).identity()['spatial']
    assert h['full'] != native(seed, 8, fixture=True).identity()['full']


@pytest.mark.parametrize('size', [5, 6, 24, 32])
def test_turn_inverse(size):
    assert turn((0,0), size, 1) == (size-1,0)
    for x, y in product(range(size), repeat=2):
        assert turn(turn((x,y), size, 3), size, 1) == (x,y)


def test_all_shifts_are_single_factor():
    s = native(9000302, 6, fixture=True)
    h = s.identity()
    assert s.cfg.feeder_spread == 1
    a,b,c,d = [s.view('C'+str(i)) for i in range(1,5)]
    assert a.world.agents[0].energy == 4 and a.physical() == s.physical()
    assert b.condition['food_distance'] == 7 and c.condition['parent_distance'] == 2
    (fx,fy), = s.world.feeders
    (gx,gy), = b.world.feeders
    assert abs(fx-gx)+abs(fy-gy) == 1
    assert b.world.food == {(x+gx-fx,y+gy-fy) for x,y in s.world.food}
    assert c.world.food == s.world.food and c.world.agents[0].energy == 6
    assert d.cfg.n_food == 1 and d.world.food < s.world.food and d.world.feeders == s.world.feeders
    assert len(d.world._food_squares()) == 9
    assert all(v.world.rng.getstate() == s.world.rng.getstate() for v in (a,b,c,d))
    for _ in range(10):
        assert d.world.take_food(*next(iter(d.world.food))) and len(d.world.food) == 1
    assert h == s.identity()
    with pytest.raises(ValueError):
        c.view('C3')
    with pytest.raises(ValueError):
        native(9000300,0,fixture=True).view('C4')
    for wrong, arm in [(4,'C1'),(0,'C2'),(1,'C3'),(0,'C5')]:
        with pytest.raises(ValueError):
            native(9000302,wrong,fixture=True).view(arm)


def test_bearing_asymmetries_and_probe_permutation():
    actor = CareControl('forage_care')
    x = torch.zeros((3,12))
    x[0,:3] = torch.tensor([.5,.5,.5])
    x[1,[0,2,6,10]] = torch.tensor([.5,.5,.25,-.25])
    assert actor(x).argmax(1).tolist() == [3,3,3]
    y = rotate_x(x, 1)
    assert y[1,1] == .5 and y[1,7] == .25 and y[1,9] == .25
    assert torch.equal(rotate_x(x,4), x)
    assert CW.tolist() == [0,3,4,2,1,5]
    assert actor(y).argmax(1).tolist() == [4,2,3]
    assert probes(actor,x)[0]['all'] == [3,2.,2]
    w = World(24,24,0,wrap_edges=False)
    w.food = {(9,10),(10,9)}
    assert w.nearest_food_direction(10,10,4)[:2] == (-.25,0.)
    assert w.normalise(-1,0) == (0,0)
    w.wrap_edges = True
    assert w.offset(0,0,12,0) == (12,0)
    assert w.normalise(-1,0) == (23,0)


def test_blind_admission_and_spatial_integrity(monkeypatch):
    monkeypatch.setattr(CareControl,'forward',lambda *a: pytest.fail('screen used teacher'))
    first = native(min(FIXTURES,key=plan.priority), 0, fixture=True)
    prior = {spatial(first.physical())}
    ledger = []
    reg = layouts.admit(prior, fixture=True, ledger=ledger)
    assert ledger[0]['reason'] == 'collision'
    assert len([r for r in ledger if r['reason']=='accepted']) == 64
    assert validate_registry(reg, prior, fixture=True)['full'] == 4800
    from phase4.campaign import starts
    for arm in ('A','B1','B2','B3','C1','C2','C3','C4'):
        p = plan.Panel(2,arm,'teacher')
        assert len(starts(p,reg)) == len(p.pairs)
    with pytest.raises(ValueError):
        validate_registry(reg,prior,fixture=False)
    b = reg['bases'][0]
    for field, bad in [('seed',reg['bases'][1]['seed']), ('stratum',[])]:
        old, b[field] = b[field], bad
        with pytest.raises(ValueError):
            validate_registry(reg, prior, fixture=True)
        b[field] = old
    b['families']['A/1']['spatial'] = next(iter(prior))
    with pytest.raises(ValueError):
        validate_registry(reg, prior, fixture=True)


def test_quota_shortfall_stops(monkeypatch):
    monkeypatch.setattr(layouts,'FIXTURES',range(9000300,9000301))
    with pytest.raises(ValueError, match='quota'):
        layouts.admit(set(), fixture=True, ledger=[])


def test_admission_replay_rejects_false_reasons_and_skipped_eligibility(monkeypatch):
    """Even a structurally consistent ledger may have bypassed a valid candidate."""
    monkeypatch.setattr(torch.nn.Module, '_call_impl', lambda *a: pytest.fail('policy query'))
    order = sorted(FIXTURES, key=lambda s: (hashlib.sha256(f'P4-v1/{s}'.encode('ascii')).digest(), s))
    first = native(order[0], 0, fixture=True)
    prior = {spatial(first.physical())}
    reg = layouts.admit(prior, fixture=True, ledger=[])
    ledger = reg['ledger']
    assert [r['seed'] for r in ledger if r['anchor']] == order
    assert ledger[0] == dict(seed=order[0], anchor=True, reason='collision')
    ledger[0]['reason'] = 'quota'
    with pytest.raises(ValueError, match='collision disposition'):
        validate_registry(reg, prior, fixture=True)
    ledger[0]['reason'] = 'collision'
    ledger[0], ledger[1] = ledger[1], ledger[0]
    with pytest.raises(ValueError, match='priority'):
        validate_registry(reg, prior, fixture=True)
    ledger[0], ledger[1] = ledger[1], ledger[0]
    # Removing this exclusion makes the first candidate eligible for an open
    # anchor. The later replacement, family hashes and quota totals still fit.
    reg['prior'] = layouts.digest([])
    assert layouts.registry_summary(reg, set(), fixture=True) == reg['diversity']
    with pytest.raises(ValueError, match='skipped earliest'):
        validate_registry(reg, set(), fixture=True)
    reg['prior'] = layouts.digest(sorted(prior))
    accepted = next(r for r in ledger if r['reason']=='accepted')
    base = reg['bases'][accepted['slot']]
    base['nest'][0] += 1
    with pytest.raises(ValueError, match='candidate identity'):
        validate_registry(reg, prior, fixture=True)
    base['nest'][0] -= 1
    # Once sealed, structural readback must not reconstruct any candidates.
    monkeypatch.setattr(layouts, 'native', lambda *a, **k: pytest.fail('unexpected candidate'))
    assert layouts.registry_summary(reg, prior, fixture=True) == reg['diversity']


def test_duplicate_or_mistyped_admission_entry_fails_before_constructor(monkeypatch):
    monkeypatch.setattr(layouts, 'native', lambda *a, **kw: pytest.fail('unexpected candidate'))
    seed = min(FIXTURES,key=plan.priority)
    row = dict(seed=seed,anchor=True,reason='quota')
    for ledger in ([row,row], [dict(row,anchor=1)], [dict(row,slot=1)],
                   [dict(row,reason='accepted',slot=-1)], [dict(row,seed=True)]):
        with pytest.raises(ValueError):
            validate_registry(dict(fixture=True,prior=layouts.digest([]),ledger=ledger),
                              set(),fixture=True)
