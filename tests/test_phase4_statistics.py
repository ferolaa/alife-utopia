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

import io
import json

from phase4.analysis import Outcomes, contrasts, coverage_changes, rotations, risks
from phase4.plan import ARMS, CONTROLLERS, DIRECTIONS, Panel, SLOTS, schedule, indices
from phase4.statistics import (Draws, bounds, compare, concordance, holm, predictive,
                               sign_tail, spearman)
from phase4.report import probe_summary, trace_report, incomplete


def test_holm_and_discrete_tails():
    assert sign_tail([3]*8)['extreme'] == 2
    assert sign_tail([3]*6+[0]*2)['extreme'] == 8
    assert sign_tail([0]*8)['p']==1
    assert sign_tail([-14,17,20,44,51,15,-8,32])['extreme']==14
    assert sign_tail([0,-2,3,-1,-2,0,0,5])['extreme']==208
    assert holm([.04,.01]) == [.04,.02]
    assert holm([.03,.04]) == [.06,.06]
    assert holm([.99,.99]) == [1.,1.]
    with pytest.raises(ValueError):
        sign_tail([1.,0.])
    with pytest.raises(ValueError):
        holm([np.nan, .1])


def test_cluster_sampling_and_exact_se():
    b=Draws()
    assert b.seeds.shape==(20000,8)
    assert (b.seeds.sum(1)==1).all()
    assert (b.bases[:,:32]+b.bases[:,32:]==2).all()
    assert (b.groups.sum(1)==32).all()
    for d in DIRECTIONS:
        assert (b.groups[:,[s.number for s in SLOTS[:32] if s.bearing==d]].sum(1)==8).all()
    x=np.tile([0.,100.],(8,1))
    r=b.estimate(x,[0,32])
    assert r['pp']==50 and r['stratified_se_pp']==50
    assert r['id95']==[50,50] and r['crossed95']==r['base95']==[0,100]
    assert np.array_equal(b.seeds,Draws().seeds)
    with pytest.raises(ValueError):
        b.estimate(x,[0,1])


def test_prediction_no_held_id_leakage_or_constant_fit():
    x=np.tile(np.arange(8),(6,1))/10
    y=x*.5
    r=predictive(x,y)
    assert all(abs(e)<1e-12 for f in r['folds'] for e in f['with_accuracy'])
    y[:,0]=.9
    assert predictive(x,y)['folds'][0]['slope']==pytest.approx(.5)
    r=predictive(np.zeros((6,8)), y)
    assert r['overall']==0 and all(f['constant'] for f in r['folds'])
    assert spearman(np.ones(5),np.arange(5)) is None
    assert spearman(np.array([0,0,1]),np.array([1,1,0]))==pytest.approx(-1)
    assert concordance([2,0,-1],[1,1,1])['ties']==1


def test_incomplete_and_duplicate_guard(tmp_path):
    a=Outcomes()
    p=Panel(0,'C1','teacher')
    with pytest.raises(ValueError):
        a.audit()
    r=[dict(fate=3,joint=1)]*48
    a.register(p,r)
    with pytest.raises(ValueError):
        a.register(p,r)
    known = {('dagger', 0, i): int(i<3) for i in range(8)}
    known.update({('matched', 0, i): 0 for i in range(8)})
    assert bounds(known,10)==[10.,50.]
    assert incomplete(tmp_path,{})['H1']['bounds_pp']==[-100.,100.]


def test_full_synthetic_assignment_with_analytic_results():
    outcomes=Outcomes()
    bases=[dict(relative=str(s.spread)) for s in SLOTS]
    for block in range(8):
        for p in schedule(block):
            records=[]
            for s,i in p.pairs:
                # Model and control outcomes are deterministic synthetic bits.
                bearing=(DIRECTIONS.index(SLOTS[s].bearing)+(int(p.arm[1]) if p.arm[0]=='B' else 0))%4
                win=(p.controller.startswith('original/dagger') and i%2==0 or
                     p.controller.startswith('deep/dagger') and p.arm=='C1' or
                     p.controller=='teacher' and bearing==1)
                records.append(dict(fate=3 if win else 0,joint=int(win)))
            outcomes.register(p,records)
    r=contrasts(outcomes,bases,{name:.9 for name in CONTROLLERS},Draws(101))
    json.dumps(r,allow_nan=False)
    h1,h2=r['primary']['H1'],r['primary']['H2']
    assert (h1['gain'],h1['loss'],h1['n'])==(4608,0,9216)
    assert h1['pp']==50 and h1['holm']==4/256 and h1['right_to_left'][0][3]==4608
    assert h2['pp']==100 and h2['n']==3072
    assert r['secondary']['C1/gap_change/deep_dagger_minus_matched']['pp']==100
    assert r['secondary']['C4/change/original/dagger']['pp']==0
    assert r['risks']['C4']['uniform']['n']==576
    assert r['risks']['C3_A']['original/fixed']['n']==4608
    assert r['rotation']['teacher']['east_minus_others_pp']==[100.]*32
    assert r['rotation']['original/dagger']['net_of_teacher']['pp']==-100.
    assert r['rotation']['teacher']['range_pp']==[100.]*32
    assert r['risks']['A']['teacher']['risk']==.25
    assert r['risks']['A']['deep/fixed']['saturated']
    from phase4.verify import independent_counts
    rows = (dict(panel=p.key, slot=s, source_index=i, elapsed=100, absorbing=0, joint=win,
                 parent_alive=win, pup_alive=win, independent=win)
            for b in range(8) for p in schedule(b) for s,i in p.pairs
            for win in [int(outcomes.data[p.arm][CONTROLLERS.index(p.controller),s,i] == 3)])
    assert independent_counts(rows,r)["primary_pairs"] == 12288


def test_fate_table_and_inverse_direction():
    a=np.tile(np.array([3,3,0,1]),(8,2,1))
    b=np.tile(np.array([0,2,3,3]),(8,2,1))
    s,_=compare(a,b,[0,32],Draws(10),[])
    assert s['gain']==s['loss']==32
    assert s['independence_gain']==s['independence_loss']==16
    assert s['right_to_left'][2][3]==16


def test_comparison_partitions_and_common_trace():
    x=np.zeros((4,12),np.float32)
    x[:,0]=np.arange(4)
    z=np.ones((4,6),np.float32)
    z[:,0]=2
    labels=np.array([1,0,1,0])
    row=dict(x=x, y=labels, action=z.argmax(1), z=z, slot=np.array([0,16,16,16]),
             index=np.array([0,6,8,12]))
    m,d=({x[i].tobytes() for i in pair} for pair in ([0,1],[1,2]))
    stream,values=io.StringIO(),{}
    trace_report('deep/matched/0','A',[(row,dict(row,action=None))],m,m,(m,d),stream,values)
    subsets={r['subset']:r for r in map(json.loads,stream.getvalue().splitlines())
             if r['trace']=='common' and r['arm']=='A'}
    assert all(subsets[k]['decisions']==1 for k in ('both','matched_only','dagger_only','neither'))
    assert values['C4_A','deep/matched/0','common']==1/3
    assert values['C2_A','deep/matched/0','common']==.5
    assert subsets['all']['direction_errors']==2
    assert 'evaluation_teacher_seen' not in subsets


def test_verified_coverage_weighting_and_deterministic_export(tmp_path):
    import gzip
    from phase4.verify import cell_coverage, independent_counts
    from phase4.report import compressed
    group = [dict(controller=f'original/dagger/{i}', arm='A', trace='common',
                  subset='all', decisions=i, metrics={'argmax':[i/10,i/20]}) for i in range(8)]
    v=cell_coverage(group)['original/dagger/A/common/all']
    assert v['decisions']==28 and v['metrics']['argmax']['n_models']==7
    assert v['metrics']['argmax']['decision']==pytest.approx(.4)
    assert v['metrics']['argmax']['identity']==pytest.approx(.2)
    with pytest.raises(ValueError):
        cell_coverage(group[1:])
    with pytest.raises(ValueError):
        independent_counts([],{})
    for j in [0,1]:
        with compressed(tmp_path/str(j)) as stream:
            stream.write('record')
        assert gzip.decompress((tmp_path/str(j)).read_bytes()) == b'record'


def test_plots_use_all_cells(tmp_path):
    from phase4.figures import figures
    case = dict(primary={h:dict(by_id_pp=list(range(8)),arm='A',contrast='deep_gap',pp=3.5)
                         for h in ('H1','H2')},
                prediction={k:np.full((6,8),.5) for k in ('heldout','joint')},
                coverage_association={f'{arm}/{arch}/{trace}':dict(x=range(8),y=range(8))
                                      for arm in ('C1','C2','C3','C4')
                                      for arch in ('deep','original')
                                      for trace in ('common','autonomous')})
    figures(tmp_path,case)
    assert {f.name for f in tmp_path.iterdir()}=={'prediction.png','coverage.png','paired.png'}
    assert all(f.read_bytes().startswith(b'\x89PNG') for f in tmp_path.iterdir())
