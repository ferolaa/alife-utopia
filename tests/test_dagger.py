"""Analytic and bounded engineering checks. No study panel is materialized here."""
from pathlib import Path
import random
import shutil
import sqlite3
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT)]
from bc import data
from dagger import design, storage
from dagger.analysis import holm, statistics
from dagger.campaign import cost
from dagger.design import DIAGNOSTIC, METHODS, Plan, Rows
from dagger.diagnostics import evaluation_keys
from dagger.learning import Curves, Learner
from dagger.rollouts import Panel, admit, collect_panel, composition, positions, selected_rows
from dagger.storage import journal, pack, unpack
from dagger.verify import expected
from v2.care_task import CareControl, CareTask
from v2.evaluation import state_hash
from v2.models import Policy


@pytest.fixture(autouse=True)
def no_study_worlds(monkeypatch):
    orig = CareTask.initialize
    def isolated(self, seed, condition, split):
        assert seed == 9_000_211 and split == 'technical'
        return orig(self, seed, condition, split)
    monkeypatch.setattr(CareTask, 'initialize', isolated)


def test_complete_budget_schedule_without_training():
    plan = Plan()
    assert plan.batches == (256,)*142+(70,)
    assert plan.audit()['diagnostic'] == DIAGNOSTIC
    assert len(set(s for r in range(1,5) for s in plan.block(r))) == 64
    for r in range(1,5):
        assert len(plan.panel(r)) == 288
        assert plan.increment == 5760
    assert [plan.budget('matched', i)['aggregate_rows'] for i in (8,16,24,32,40)] == [
        36422, 42182, 47942, 53702, 59462]
    for m in METHODS:
        stages = [plan.budget(m, i) for i in range(41)]
        assert stages[-1]['additional_labels'] == (0 if m == 'fixed' else 23040)
        assert stages[-1]['updates'] == 5720
        assert stages[-1]['presentations'] == 1456880
        assert all(s['updates'] == i*143 and s['presentations'] == i*36422 for i,s in enumerate(stages))
    fit, evaluation = expected(plan)
    assert len(fit) == 1680+2*68 and len(evaluation) == 290
    keys = list(evaluation_keys(plan))
    assert sum(job[-1]=='sampled' for _,job in keys) == 64
    assert sum(job[-1]=='greedy' for _,job in keys) == 224
    assert len(plan.panel('diagnostic')) == 144


@pytest.mark.parametrize('other', [9_002_000, 9_004_000, 9_006_000, 4_000_000, 4_999_999, 9_008_001])
def test_seed_collision_is_rejected_before_any_rollout(monkeypatch, other):
    monkeypatch.setattr(design, 'ADDITIONS', (other,)+design.ADDITIONS[1:])
    with pytest.raises(ValueError, match='allocation'):
        Plan().panel(1)


def test_allocations_and_binding_fail_closed(monkeypatch):
    with pytest.raises(ValueError):
        Plan().panel(0)
    with pytest.raises(ValueError):
        Plan().panel('heldout')
    with monkeypatch.context() as scope:
        scope.setattr(data, 'SEEDS', dict(data.SEEDS, diagnostic=(9_008_000,)))
        with pytest.raises(ValueError, match='allocation'):
            Plan().audit()
    def invalid(directory, supplied):
        assert supplied == design.DATASET
        raise ValueError('dataset identity')
    monkeypatch.setattr(data, 'verify_dataset', invalid)
    with pytest.raises(ValueError, match='identity'):
        design.initial_data('other')


def test_systematic_offsets_independent_of_global_rng():
    plan = Plan()
    before = torch.get_rng_state()
    seeds = np.concatenate([plan.offsets(i) for i in range(1,5)])
    assert torch.equal(before, torch.get_rng_state())
    expected_u = torch.rand(1152, dtype=torch.float64, generator=torch.Generator().manual_seed(271828))
    np.testing.assert_array_equal(seeds, expected_u.numpy())
    assert len(set(seeds)) == 1152
    for length in (20,22,59,100,141):
        for u in (0, .5, seeds[0], np.nextafter(1., 0.)):
            idx = positions(length, u)
            assert idx.min() >= 0 and idx.max() < length and len(set(idx)) == 20
    assert positions(100,.5).tolist() == list(range(2,100,5))
    assert positions(100,0).tolist() != positions(100,.9).tolist()
    # Integrate over all length equal subintervals. Every decision gets 20 votes.
    for length in (22, 75, 141):
        ix = np.concatenate([positions(length,(j+.5)/length) for j in range(length)])
        assert np.all(np.bincount(ix) == 20)
    with pytest.raises(ValueError, match='short'):
        positions(19,.1)
    with pytest.raises(ValueError, match='offset'):
        positions(100,1)


def test_offline_teacher_free_collection_and_failed_families(monkeypatch):
    plan = Plan(True)
    policy = Policy('original', 2)
    with torch.no_grad():
        for p in policy.parameters():
            p.zero_()
    h, py, cpu, npr = state_hash(policy), random.getstate(), torch.get_rng_state(), np.random.get_state()
    calls = []
    def poisoned(self, x):
        calls.append(x.clone())
        return torch.eye(6)[torch.full((len(x),), 5)]
    with monkeypatch.context() as scope:
        scope.setattr(CareControl, 'forward', poisoned)
        panel = collect_panel(plan, 1, policy, 'greedy')
        assert calls == [] and any(not w['parent_alive'] for w in panel.worlds)
        targets = admit(plan, 1, panel, 'dagger')
        assert len(calls) == 1 and calls[0].shape == (40,12)
        assert np.all(targets['label'] == 5) and not panel.arrays['action'].any()
        assert torch.equal(calls[0], torch.from_numpy(panel.arrays['x'][targets['index']]))
    pristine = collect_panel(plan, 1, policy, 'greedy')
    assert pristine.encode() == panel.encode()
    assert torch.equal(cpu, torch.get_rng_state()) and random.getstate() == py
    np.testing.assert_equal(np.random.get_state(), npr)
    assert policy.training and state_hash(policy) == h
    real = admit(plan, 1, panel, 'dagger')
    assert not (real['label'] == 5).any()
    for sl in panel.slices():
        assert np.count_nonzero((real['index']>=sl.start) & (real['index']<sl.stop)) == 20
    assert cost(panel, False)['expert_rows'] == 0
    assert cost(panel, False)['student_controlled'] == len(panel.arrays['x'])
    assert all(np.array_equal(real[k], targets[k]) for k in ('index',))
    panel.worlds[0]['independent'] = not panel.worlds[0]['independent']
    assert np.array_equal(admit(plan,1,panel,'dagger')['index'], real['index'])


def test_matched_steering_labels_repeats_and_replay_guards(monkeypatch):
    plan = Plan(True)
    panel = collect_panel(plan, 1, CareControl(data.TEACHER), 'sampled')
    saved = Panel.decode(panel.encode()).check(plan, 1, panel)
    assert saved.arrays['x'].tobytes() == panel.arrays['x'].tobytes()
    assert cost(saved, True)['expert_rows'] == len(saved.arrays['action'])
    monkeypatch.setattr(CareControl, 'forward', lambda *args: pytest.fail('redundant expert query'))
    sample = admit(plan,1,saved,'matched')
    ix = sample['index']
    np.testing.assert_array_equal(sample['label'], saved.arrays['action'][ix])
    comp = composition(saved, ix)
    assert comp['admitted']['roles'][1] > 0 and sum(comp['admitted']['roles']) == 40
    saved.arrays['x'].fill(0)
    repeated = selected_rows(plan,1,saved,'matched',sample)
    assert len(repeated.y) == 40 and len(torch.unique(repeated.x, dim=0)) == 1
    with pytest.raises(ValueError, match='origin'):
        selected_rows(plan,1,saved,'matched',dict(sample, label=sample['label']^1))
    with pytest.raises(ValueError, match='origin'):
        selected_rows(plan,1,saved,'matched',dict(sample, index=ix[::-1]))
    with pytest.raises(ValueError, match='seed'):
        saved.check(plan, 2)
    saved.worlds[0]['world_seed'] = DIAGNOSTIC[0]
    with pytest.raises(ValueError, match='seed'):
        selected_rows(plan,1,saved,'matched',sample)


@pytest.mark.parametrize('arch', ['original','deep'])
def test_adam_permutation_and_exact_next_update(arch):
    plan, gen = Plan(True), torch.Generator().manual_seed(12)
    a = Learner(arch, 1, 'synthetic')
    d = Rows(torch.randn(61,12,generator=gen), torch.randint(6,(61,),generator=gen))
    for _ in range(8):
        a.advance(plan,'fixed',d)
    d = d.append(Rows(torch.zeros(40,12),torch.ones(40,dtype=torch.long)))
    a.advance(plan,'matched',d)
    blob = a.save('round1')
    assert a.cursor == 61 and len(a.permutation) == 101
    with pytest.raises(ValueError, match='provenance'):
        Learner.load(blob,(arch,1),'synthetic','other',9,a.hashes())
    with pytest.raises(ValueError, match='state'):
        Learner.load(blob,(arch,1),'synthetic','round1',9,dict(a.hashes(),adam='wrong'))
    b = Learner.load(blob,(arch,1),'synthetic','round1',9,a.hashes())
    for _ in range(7):
        a.advance(plan,'matched',d)
        b.advance(plan,'dagger',d)
        assert a.hashes() == b.hashes()
    assert a.cursor == 8*61 % 101


def test_full_size_permutations_cross_tail_and_round_boundaries():
    plan = Plan()
    obj = Learner('original',0,'no-optimizer-steps')
    reference = torch.Generator().manual_seed(1729)
    n = 42182
    indices = torch.cat([obj.indices(n, count) for count in plan.batches*8])
    want = torch.cat([torch.randperm(n, generator=reference) for _ in range(7)])
    assert torch.equal(indices, want[:291376])
    assert torch.equal(obj.engine.generator.get_state(), reference.get_state())
    assert obj.engine.updates == 0


def test_two_heldout_references_with_unequal_multiplicity():
    x = torch.eye(12)
    d = Rows(x[:1],torch.tensor([0]))
    held = Rows(x[[0,0,0,1,2]],torch.tensor([0,0,0,1,1]))
    curves = Curves(d,held)
    policy = Policy()
    with torch.no_grad():
        for p in policy.parameters():
            p.zero_()
    ag = d.append(Rows(x[1:2],torch.tensor([1])))
    stats = curves.measure(policy,ag)['heldout_argmax']
    assert stats['original_training']['seen']['decisions'] == 3
    assert stats['model_training']['seen']['decisions'] == 4
    assert stats['model_training']['seen']['decision_weighted'] == .75
    assert stats['model_training']['seen']['unique_observation_weighted'] == .5
    assert stats['original_training']['unseen']['decisions'] == 2


def test_crossed_resampling_effects_holm_and_exact_sign_flips():
    y = np.zeros((2,3,8,8,18),dtype=int)
    y[0,2,:,:,:9] = 1
    y[1,2] = 1
    args = (y,tuple(range(8)),DIAGNOSTIC)
    report = statistics(*args)
    assert report == statistics(*args)
    a,b,c = report['contrasts'].values()
    assert [r['mean_pp'] for r in (a,b,c)] == [50,100,50]
    assert a['sign_flip_p'] == 2/256 and c['holm_p'] == 6/256
    assert c['crossed_95_pp'] == [50.,50.] and a['paired_pp'] == [50.]*8
    assert holm([.09,.001,.016]) == [.09,.003,.032]
    y[0,2,:,0] = 0
    a = statistics(*args)['contrasts']['original_dagger_minus_matched']
    assert len(set(a['bootstrap_95_pp'])) == 1 and len(set(a['crossed_95_pp'])) == 2
    assert a['omit_geometry_pp'][0] == 50
    with pytest.raises(ValueError, match='complete'):
        statistics(y[:,:,:7],args[1],args[2])


def test_lossless_roundtrip_corruption_and_truncation(tmp_path):
    raw = np.zeros((4096,12),np.float32)
    raw[0,0] = -0.
    raw[1,0] = np.nextafter(np.float32(.5),np.float32(1))
    blob = pack({'x':raw},n=4096)
    arrays, meta = unpack(blob)
    assert len(blob) < raw.nbytes//10
    assert arrays['x'].tobytes() == raw.tobytes() and meta['n'] == 4096
    file = tmp_path/'compressed.db'
    with journal(file, {'test':True}, create=True, writable=True) as log:
        head = log.add('test',meta,blob)
        with pytest.raises(ValueError,match='duplicate'):
            log.add('test',meta,blob)
    with pytest.raises(FileExistsError), journal(file, {'test':True}, create=True, writable=True):
        pass
    with pytest.raises(ValueError, match='manifest'), journal(file,{'test':False}):
        pass
    with pytest.raises(ValueError, match='head'), journal(file, expected_head='old'):
        pass
    with journal(file, expected_head=head) as log:
        assert log.read('test') == blob
    with sqlite3.connect(file) as db:
        db.execute("UPDATE evidence SET body=? WHERE name='test'",(blob[:-1],))
    with pytest.raises(ValueError, match='chain'), journal(file):
        pass


def test_disk_reserve_and_failed_transaction(tmp_path,monkeypatch):
    file = tmp_path/'safe.db'
    with journal(file, {'test':True}, create=True, writable=True) as log:
        head = log.head
        with monkeypatch.context() as scope:
            used = shutil.disk_usage(tmp_path)
            scope.setattr(storage.shutil, 'disk_usage', lambda path: used._replace(free=1024))
            with pytest.raises(OSError, match='insufficient space'):
                log.add('full', {}, b'test')
            assert log.head == head and 'full' not in log.index
        log.db.execute("CREATE TEMP TRIGGER fail BEFORE INSERT ON evidence BEGIN SELECT RAISE(ABORT,'stop'); END")
        with pytest.raises(sqlite3.IntegrityError):
            log.add('interrupted', {}, b'test')
    with journal(file, expected_head=head) as log:
        assert list(log.index) == ['manifest']


def test_admission_rejects_diagnostic_before_teacher(monkeypatch):
    monkeypatch.setattr(CareControl, 'forward', lambda *a: pytest.fail('expert queried'))
    with pytest.raises(ValueError, match='round'):
        admit(Plan(), 'diagnostic', None, 'dagger')


def test_all_four_quotas_on_synthetic_lengths():
    plan = Plan()
    total = 0
    for r in range(1, 5):
        # No seed is instantiated. Vary length over every plausible adult decision count.
        samples = [positions(22+i%120, u) for i, u in enumerate(plan.offsets(r))]
        assert all(len(np.unique(x)) == 20 for x in samples)
        assert sum(map(len, samples)) == 5760
        total += sum(map(len, samples))
    assert total == 23040


def test_reject_incomplete_cli_job_before_open(tmp_path):
    from experiments.dagger import main
    with pytest.raises(SystemExit):
        main(['train', '--data', str(tmp_path/'none'), '--db', str(tmp_path/'none.db'),
              '--architecture', 'deep', '--method', 'matched'])
    assert not list(tmp_path.iterdir())
