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

from bc.artifacts import frozen
from bc.evaluation import Greedy, parental_recovery
from dagger.design import DATASET, Plan
from dagger.learning import fingerprint
from dagger.storage import checkpoint, pack
from phase4.frozen import Endpoint, decode_endpoint, endpoint
from phase4.layouts import native
from phase4.report import summary, accumulate
from phase4.rollout import (family, raw_panel, validate_raw, check_events, ATTENDED,
                            CARE, P_FEED, Q_FEED)
from phase4.scoring import labels, score, mechanisms, membership, scores, check_score
from v2.evaluation import state_hash
from v2.care_task import CONDITIONS, CareControl
from v2.models import Policy
from collections import Counter
from copy import deepcopy


def synthetic_checkpoint(arch):
    policy = Policy(arch, 1)
    data = dict(policy=policy.state_dict(), adam={'sentinel':torch.tensor([8])},
                rng=torch.Generator().manual_seed(1729).get_state(),
                permutation=torch.empty(0,dtype=torch.int32), cursor=0, interval=40,
                updates=5720, presentations=1456880, aggregate=DATASET, dataset=DATASET,
                config=dict(architecture=arch, seed=1, shuffle_seed=1729))
    h = dict(weights=state_hash(policy), adam=fingerprint(data['adam']),
             shuffle=fingerprint(data['rng']), order=fingerprint((data['permutation'],0)))
    return data, dict(states=h, aggregate=DATASET, interval=40, budget=Plan().budget('fixed',40),
                      scores={'heldout':{'all':{'accuracy':.25}}})


@pytest.mark.parametrize('arch,n',[('original',234),('deep',5382)])
def test_synthetic_checkpoint_identity_no_optimizer(arch,n,monkeypatch):
    monkeypatch.setattr(torch.optim, 'Adam', lambda *a, **kw: pytest.fail('created optimizer'))
    raw, meta = synthetic_checkpoint(arch)
    blob = checkpoint(raw)
    before = torch.random.get_rng_state()
    ep = decode_endpoint(blob, meta, 'receipt', f'{arch}/fixed/1')
    assert ep.weights == state_hash(ep.actor) and sum(p.numel() for p in ep.actor.parameters()) == n
    assert not ep.actor.training and not any(p.requires_grad for p in ep.actor.parameters())
    assert torch.equal(before,torch.random.get_rng_state())
    assert ep.heldout == .25
    for field, value in [('interval',39),('dataset','bad'),('updates',0),('aggregate','wrong'),
                         ('config',{}),('adam',{}),('rng',torch.zeros(4)),('cursor',2)]:
        with pytest.raises(ValueError):
            decode_endpoint(checkpoint(dict(raw,**{field:value})),meta,'ref',f'{arch}/fixed/1')
    raw['policy']['net.0.weight'].fill_(torch.nan)
    with pytest.raises(ValueError):
        decode_endpoint(checkpoint(raw),meta,'ref',f'{arch}/fixed/1')


@pytest.mark.parametrize('arch', ['original','deep'])
@pytest.mark.parametrize('greedy', [False, True])
def test_logged_parity_and_rng(arch,greedy):
    policy = Policy(arch,8)
    actor = Greedy(policy) if greedy else policy
    before = torch.random.get_rng_state()
    s = native(9000302,8,fixture=True)
    initial = s.identity()
    with frozen(policy):
        ep, mask, facts, gains = family(s,actor)
        plain = CareTask().collect(actor,s.seed,CONDITIONS[8],split='technical')
    assert ep.transitions == plain.transitions and ep.events == plain.events
    assert ep.initial_hash == plain.initial_hash
    assert all(plain.metrics[k] == v for k,v in ep.metrics.items())
    assert facts[:2] == tuple(plain.metrics[k] or 0 for k in ['parent_death_tick','pup_death_tick'])
    assert np.count_nonzero(mask & P_FEED) == plain.metrics['parent_feeds']
    assert np.count_nonzero(mask & Q_FEED) == plain.metrics['pup_feeds']
    assert initial == s.identity() and torch.equal(before,torch.random.get_rng_state())
    check_events(mask, facts, gains, 12.)


def test_labels_excluded_from_student_collection(monkeypatch):
    actor = Policy('original', 0)
    ep = Endpoint(actor, 'test',state_hash(actor),'synthetic',.2)
    s = [native(9000302,0,fixture=True)]
    ref = validate_raw(raw_panel(s, endpoint(None,'teacher'),neural=False),[6],False)
    a = raw_panel(s,ep,neural=True)
    raw = validate_raw(a,[6],True)
    assert np.array_equal(raw['action'], raw['logits'].argmax(1))
    monkeypatch.setattr(CareControl,'forward',lambda *args:pytest.fail('teacher influenced student'))
    assert raw_panel(s,ep,neural=True) == a
    monkeypatch.setattr('phase4.scoring.labels',lambda x:np.full(len(x),5,np.uint8))
    off = score(raw,ref,ep,neural=True,anchor=False)
    assert np.all(check_score(off,raw,ref,True,False)[0]['label']==5)
    assert raw_panel(s,ep,neural=True) == a
    bad = raw.copy()
    bad['logits'][0,0] = np.inf
    with pytest.raises(ValueError):
        validate_raw(pack(bad),[6],True)
    with pytest.raises(ValueError,match='controller'):
        raw_panel(s,Endpoint(actor,'test','bad','id',None),neural=True)


def test_death_tick_rescue_and_debt():
    mask = np.zeros(100,dtype='u1')
    mask[:26] = CARE
    zero = np.zeros((2,2))
    check_events(mask,(24,26,26,0,0),zero,6.)
    mask[23] |= P_FEED
    # A feed on the would-be fatal action rescues the parent before the starvation check.
    check_events(mask,(72,26,72,0,0),np.array([[12.,0.],[0.,0.]]),6.)
    mask[23] &= 254
    mask[0] |= ATTENDED
    with pytest.raises(ValueError,match='neglect'):
        check_events(mask,(24,26,26,0,0),zero,6.)
    mask[0] = CARE
    mask[24] |= ATTENDED
    with pytest.raises(ValueError,match='care'):
        check_events(mask,(24,26,26,0,0),zero,6.)


@pytest.mark.parametrize('death,fate',[(59,1),(60,1),(61,2),(100,2),(0,3)])
def test_independence_boundaries(death, fate):
    p = death or 100
    a = np.arange(p)
    t = np.r_[a, np.arange(59,100)]
    m = np.zeros((1,100),np.uint8)
    m[0,:59] = CARE|ATTENDED
    raw = dict(events=m, facts=np.array([[death,0,100,1,int(not death)]]),
               agent=np.r_[np.zeros(p),np.ones(41)], tick=t, action=np.zeros(len(t)),
               gains=np.zeros((1,2,2)))
    r, = mechanisms(raw, np.zeros(len(t)), np.zeros(len(t),bool))
    assert (r['fate'],r['live_independence'],r['later_loss']) == (fate,int(fate>1),int(fate==2))
    assert r['posthumous'] == int(fate==1)
    assert r['parent_ticks']==p and r['offspring']['maturation'][0]==1
    c=Counter()
    accumulate(c,r)
    assert summary(c)['recovery'] is None


@pytest.mark.parametrize('first,streak,death,expect',[(89,97,100,True),(90,91,None,None),
    (89,98,None,False),(1,2,4,False),(1,2,5,True),(1,10,None,False)])
def test_parental_recovery(first,streak,death,expect):
    rows=[dict(tick=i,agent=0,action=int(i < streak),label=0) for i in range(first, min(100,first+12))]
    rows += [dict(tick=j,agent=1,action=0,label=0) for j in range(first,100)]
    d=parental_recovery(rows,death)
    assert d['recovered'] is expect and d['horizon_censored'] == (first>=90)


def test_exact_identity_and_analytic_logits():
    x=np.zeros((3,12),np.float32)
    x[2,0]=-0.
    seen=membership(x,{x[0].tobytes()})
    assert seen.tolist()==[True,True,False]
    y=labels(x)
    assert np.all(y==3)
    z=np.zeros((3,6),np.float32)
    z[2,3]=np.log(5.)
    a=np.array([3,3,0])
    one, empty=scores(x,a,y,z,dict(all=np.ones(3,bool),none=np.zeros(3,bool)))
    assert one['unique']==2 and one['metrics']['executed']==[2/3, .5]
    assert one['metrics']['argmax']==[1/3, .5]
    assert one['metrics']['probability'][0]==pytest.approx((2/6+.5)/3)
    assert one['metrics']['margin'][1]==pytest.approx(np.log(5.)/2)
    assert empty['metrics']['argmax']==[None,None]


def test_greedy_ties_and_state_mutation():
    policy = Policy()
    for p in policy.parameters():
        p.detach().zero_()
    assert int(Greedy(policy)(torch.zeros((1,12))).argmax(1)) == 0
    with pytest.raises(RuntimeError, match='changed'):
        with frozen(policy):
            next(policy.parameters()).fill_(1)
