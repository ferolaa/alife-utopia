"""Analytical coverage checks. Inputs are arrays, never trajectories from a simulator."""
from collections import Counter, defaultdict
import io
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT)]

from phase4.analysis import Outcomes, contrasts
from phase4.plan import ARMS, CONTROLLERS, NEURAL, SLOTS, schedule
from phase4.report import panel_parts, trace_report
from phase4.statistics import Draws
from phase4.verify import cell_coverage
from v2.care_task import CareTask


@pytest.fixture(autouse=True)
def arrays_only(monkeypatch):
    def forbidden(*a, **kw):
        pytest.fail('coverage constructed a world or called a controller')
    monkeypatch.setattr(CareTask, 'initialize', forbidden)
    monkeypatch.setattr(torch.nn.Module, '_call_impl', forbidden)
    before = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(before)


# The first two differ only by the sign bit. The next two are adjacent float32s.
X = np.zeros((5, 12), np.float32)
X[:, 0] = [0., -0., 1., np.nextafter(np.float32(1), np.float32(2)), 2.]
KEY = [r.tobytes() for r in X]
LABEL = np.array([1, 2, 0, 3, 4], 'u1')
ORIGINAL = {KEY[0]}
M, D = ORIGINAL | {KEY[1]}, ORIGINAL | {KEY[2]}
SHIFTS = ('C1', 'C2', 'C3', 'C4')
REPORT_ARMS = (*ARMS, *(s+'_A' for s in SHIFTS))


def visits(slot, idx, ids, actions, *, common=False):
    n = len(ids)
    logits = np.zeros((n, 6), np.float32)
    logits[np.arange(n), actions] = np.arange(1, n+1)
    return dict(slot=np.full(n, slot), index=np.full(n, idx), x=X[ids], y=LABEL[ids],
                z=logits, action=None if common else np.asarray(actions, 'u1'))


def export(chunks, name='deep/matched/0', arm='A', original=ORIGINAL, model=M, pair=(M,D)):
    stream, values = io.StringIO(), {}
    trace_report(name, arm, chunks, original, model, pair, stream, values)
    rows = [json.loads(line) for line in stream.getvalue().splitlines()]
    by_view = defaultdict(dict)
    for r in rows:
        bucket = by_view[r['arm'], r['trace']]
        assert r['controller'] == name and r['subset'] not in bucket
        bucket[r['subset']] = r
    return by_view, values, rows


def counts(row):
    return tuple(row[k] for k in ('decisions', 'unique', 'teacher_moves', 'direction_errors'))


@pytest.mark.parametrize('shift,excluded', [('C1',(16,8)), ('C2',(16,0)),
                                           ('C3',(16,7)), ('C4',(0,6))])
def test_unequal_matched_visits_and_restricted_teacher(shift, excluded):
    # (16,6) qualifies for all four shifts. The other family differs on one axis.
    # ID 4 is visited by the selected student and only the excluded teacher.
    selected = (visits(16, 6, [0,4,4,2], [1,0,0,0]),
                visits(16, 6, [0,0,1,2,3], [1,1,1,0,0], common=True))
    unrelated = (visits(*excluded, [3], [3]),
                 visits(*excluded, [4,4], [4,4], common=True))
    data, values, _ = export([unrelated, selected])
    ref = shift+'_A'
    own, common = data[ref,'autonomous'], data[ref,'common']
    assert len(set(KEY)) == 5
    assert counts(data['A','autonomous']['evaluation_teacher_seen']) == (5,4,4,2)
    assert {k:counts(v) for k,v in own.items()} == {
        'all': (4,3,3,2), 'original_seen': (1,1,1,0), 'original_unseen': (3,2,2,2),
        'model_seen': (1,1,1,0), 'model_unseen': (3,2,2,2),
        'evaluation_teacher_seen': (2,2,1,0), 'evaluation_teacher_unseen': (2,1,2,2)}
    assert {k:counts(v) for k,v in common.items()} == {
        'all': (5,4,4,2), 'original_seen': (2,1,2,0), 'original_unseen': (3,3,2,2),
        'model_seen': (3,2,3,1), 'model_unseen': (2,2,1,1),
        'both': (2,1,2,0), 'matched_only': (1,1,1,1),
        'dagger_only': (1,1,0,0), 'neither': (1,1,1,1)}
    assert own['all']['metrics']['executed'] == [1/2, 2/3]
    assert common['all']['metrics']['argmax'] == [3/5, 1/2]
    assert common['model_seen']['metrics']['executed'] == [2/3, 1/2]
    assert common['all']['metrics']['margin'] == [3., (1.5+3+4+5)/4]
    assert values[ref,'deep/matched/0','autonomous'] == 1/4
    assert values[ref,'deep/matched/0','common'] == 3/5
    # If these were recorded as a separate physical view, the outputs must agree.
    physical, _, _ = export([selected], arm=shift)
    for trace in ('common','autonomous'):
        expected = {k:dict(r, arm=ref) for k,r in physical[shift,trace].items()}
        assert data[ref,trace] == expected
    # The unrelated family is eligible for each of the three other references.
    for other in set(SHIFTS)-{shift}:
        assert data[other+'_A','autonomous']["evaluation_teacher_unseen"]['decisions'] == 0


@pytest.mark.parametrize('shift,n', [('C1',384), ('C2',384), ('C3',576), ('C4',576)])
def test_exact_factorial_membership_and_empty_complements(shift, n):
    # Independent of SLOTS, indices() and the implementation's selection masks.
    keys = list(product(range(64), range(18)))
    factors = list(product((4,6,8), (6,12,20), (0,4)))
    def eligible(s, i):
        d, e, p = factors[i]
        return dict(C1=e==6, C2=d==6, C3=p==0, C4=(s//16)%2==1)[shift]
    x = np.zeros((1152,12),np.float32)
    x[:,0] = np.arange(1152)
    pool = {row.tobytes() for row,k in zip(x,keys) if eligible(*k)}
    assert len(pool) == n
    r = dict(x=x, y=np.ones(len(x), 'u1'), z=np.zeros((len(x),6), np.float32),
             action=np.zeros(len(x),'u1'), slot=np.array(keys)[:,0], index=np.array(keys)[:,1])
    data, values, _ = export([(r,dict(r,action=None))], original=pool, model=pool, pair=(pool,pool))
    for trace in ('common','autonomous'):
        view = data[shift+'_A',trace]
        assert values[shift+'_A','deep/matched/0',trace] == 1
        for k in ('all','model_seen','original_seen','both' if trace=='common' else 'evaluation_teacher_seen'):
            assert counts(view[k]) == (n,n,n,n)
        for k in ('model_unseen','original_unseen',*(
                ('matched_only','dagger_only','neither') if trace=='common' else ('evaluation_teacher_unseen',))):
            assert counts(view[k]) == (0,0,0,0)
            assert all(v == [None,None] for v in view[k]['metrics'].values())


def test_no_matching_visits_keeps_rows_and_undefined_rates():
    # A partial array fixture can have no spread-one observations.
    row = visits(0, 0, [0], [1])
    data, values, _ = export([(row,dict(row,action=None))])
    for trace in ('common','autonomous'):
        assert values['C4_A','deep/matched/0',trace] is None
        assert data['C4_A',trace].keys() == data['A',trace].keys()
        for r in data['C4_A',trace].values():
            assert counts(r) == (0,0,0,0)
            assert all(v == [None,None] for v in r['metrics'].values())


def test_every_controller_view_trace_and_cell_coverage():
    rows = []
    for c in CONTROLLERS:
        method = NEURAL[c][1] if c in NEURAL else None
        model = {'matched':M, 'dagger':D}.get(method, ORIGINAL)
        pair = (M,D) if method in ('matched','dagger') else None
        chunk = (visits(16,6,[0,0,1],[1,1,2]), visits(16,6,[0,2],[1,1],common=True))
        if method is None:
            chunk = tuple(dict(r,z=None) for r in chunk)
        for a in ARMS:
            rows.extend(export([chunk], c, a, ORIGINAL, model, pair)[2])
    actual = Counter((r['controller'],r['arm'],r['trace'],r['subset']) for r in rows)
    expected = set()
    for c, a in product(CONTROLLERS, REPORT_ARMS):
        base = {'all','original_seen','original_unseen'}
        if c in NEURAL:
            base |= {'model_seen','model_unseen'}
            pair = {'both','matched_only','dagger_only','neither'} if '/fixed/' not in c else set()
            expected.update((c,a,'common',k) for k in base | pair)
        expected.update((c,a,'autonomous',k) for k in base | {'evaluation_teacher_seen','evaluation_teacher_unseen'})
    assert len(expected) == 8568 and actual == Counter(expected)
    cells = cell_coverage(iter(rows))
    assert len(cells) == 1056
    for a in REPORT_ARMS:
        empty = cells[f'deep/dagger/{a}/common/matched_only']
        assert empty['decisions'] == 0
        assert empty['metrics']['argmax'] == dict(n_models=0, decision=None, identity=None)
        assert cells[f'original/matched/{a}/autonomous/model_seen']['decisions'] == 24
        assert cells[f'original/dagger/{a}/autonomous/model_seen']['decisions'] == 16
        assert cells[f'original/dagger/{a}/common/model_seen']['decisions'] == 16


def test_matched_reporting_preserves_paired_survival_and_family_counts():
    """Two non-zero primary contrasts. Matched traces must never register extra families."""
    def synthetic(n, success):
        ticks = np.r_[np.arange(59),np.repeat(np.arange(59,100),2)] if success else np.arange(16)
        roles = np.r_[np.zeros(59),np.tile([0,1],41)] if success else np.zeros(16)
        facts = [0,0,100,1,1] if success else [16,26,26,0,0]
        length = n*len(ticks)
        return dict(x=np.zeros((length,12),np.float32), tick=np.tile(ticks.astype('u1'),n),
                    agent=np.tile(roles.astype('u1'),n), action=np.zeros(length,'u1'),
                    facts=np.tile(np.asarray(facts,'u1'),(n,1)), events=np.zeros((n,100),'u1'),
                    gains=np.zeros((n,2,2)))

    outcomes, totals, chunks = Outcomes(), defaultdict(Counter), {}
    for block in range(8):
        for panel in schedule(block):
            n = len(panel.pairs)
            if panel.key not in ('2/A/original/dagger/0', '2/C1/deep/matched/1'):
                outcomes.register(panel,[dict(fate=0,joint=0)]*n)
                continue
            raw, ref = synthetic(n,True), synthetic(n,False)
            raw['logits'] = np.zeros((n*141,6),np.float32)
            offline = dict(label=raw['action'],common=np.zeros((n*16,6),np.float32))
            chunks[panel] = panel_parts(panel,raw,ref,offline,M,outcomes,io.StringIO(),totals)
    bases = [dict(relative=str(s.spread)) for s in SLOTS]
    held = dict.fromkeys(NEURAL, .75)
    draws = Draws(41)
    before = contrasts(outcomes,bases,held,draws)['primary']
    for panel, chunk in chunks.items():
        name = panel.controller
        result, _, _ = export([chunk],name,panel.arm,model=D if '/dagger/' in name else M)
        if panel.arm == 'A':
            for shift, n in zip(SHIFTS,[48,48,72,144]):
                view = shift+'_A'
                assert totals[name,view]['assigned'] == totals[name,view]['joint'] == n
                assert result[view,'common']['all']['decisions'] == n*16
                assert result[view,'autonomous']['all']['decisions'] == n*141
    after = contrasts(outcomes,bases,held,draws)['primary']
    assert before == after
    for h,n,gain,loss in [('H1',9216,144,0),('H2',3072,0,48)]:
        assert (after[h]['n'],after[h]['gain'],after[h]['loss']) == (n,gain,loss)
        assert after[h]['pp'] == 100*(gain-loss)/n
        assert after[h]['holm'] == 1.
