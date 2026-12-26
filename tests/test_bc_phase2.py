"""Analytical scores and small technical fixtures. No training or study trajectories."""
import json
import math
from pathlib import Path
import random
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT)]
from bc import audit, data, evaluation
from bc.coverage import coverage, record_predictions
from v2.care_task import CareTask, CareCondition
from v2.evaluation import state_hash
from v2.models import Policy


@pytest.fixture(autouse=True)
def fixtures_only(monkeypatch):
    blocks = {'train': (9_000_101,), 'heldout': (9_000_102,), 'diagnostic': (9_000_103,)}
    initialize = CareTask.initialize

    def guarded(task, seed, condition, split):
        assert split == 'technical' and (seed,) in blocks.values()
        return initialize(task, seed, condition, split)

    monkeypatch.setattr(CareTask, 'initialize', guarded)
    monkeypatch.setattr(data, 'SEEDS', blocks)
    monkeypatch.setattr(data, 'CONDITIONS', (CareCondition(4, 6., 4), CareCondition(8, 6., 0)))


def test_analytic_scores_before_point_mass_and_ties():
    rows = [dict(action=1, label=0), dict(action=0, label=1), dict(action=1, label=1)]
    z = torch.zeros(3, 6, dtype=torch.float64)
    z[0, 0] = math.log(5)
    z[2, 1] = 10000
    record_predictions(rows, z)
    a, b, c = rows
    assert a['teacher_action_probability'] == pytest.approx(.5)
    assert a['entropy_nats'] == pytest.approx(-.5*math.log(.5) - .5*math.log(.1))
    assert a['top_two_logit_margin'] == pytest.approx(math.log(5))
    assert a['argmax_agrees'] and not a['executed_agrees']
    assert b['argmax_action'] == 0 and not b['argmax_agrees']
    assert b['teacher_action_probability'] == pytest.approx(1/6)
    assert b['entropy_nats'] == pytest.approx(math.log(6))
    assert b['top_two_logit_margin'] == 0 and c['entropy_nats'] == 0
    with pytest.raises(ValueError):
        record_predictions(rows, z[:2])
    z[0, 0] = float('nan')
    with pytest.raises(ValueError):
        record_predictions(rows, z)


def test_exact_categories_and_unique_conditional_means():
    x = torch.zeros(6, 12)
    x[:, 0] = .5
    x[3, 1] = -0.
    x[4:, 0] = torch.nextafter(x[0, 0], torch.tensor(1.))
    rows = [dict(observation=obs, label=0, action=a)
            for obs, a in zip(x.tolist(), (0, 1, 1, 0, 0, 1))]
    z = torch.zeros(6, 6)
    z[3, 1] = 2.
    record_predictions(rows, z)
    report = coverage(x[[0, 3]], rows)
    assert report['overlap']['unique_seen'] == 2 and report['overlap']['unique_unseen'] == 1
    seen = report['seen']
    assert seen['decisions'] == 4 and seen['unique_observations'] == 2
    assert seen['decision_weighted']['executed_agreement'] == .5
    assert seen['unique_observation_weighted']['executed_agreement'] == pytest.approx((1/3+1)/2)
    assert seen['decision_weighted']['argmax_agreement'] == .75
    assert seen['unique_observation_weighted']['argmax_agreement'] == .5
    assert seen['unique_observation_weighted']['top_two_logit_margin'] == 1
    assert report['unseen']['decision_weighted']['executed_agreement'] == .5
    assert report['all']['unique_observation_weighted']['executed_agreement'] == pytest.approx((1/3+1+.5)/3)
    empty = coverage(x, rows)['unseen']
    assert empty['decisions'] == 0 and empty['decision_weighted'] is None
    assert empty['unique_observation_weighted'] is None


def test_training_and_diagnostic_teacher_coverage_are_distinct():
    x = torch.eye(12)[:3]
    a, b, c = [dict(observation=row, label=1, action=1) for row in x.tolist()]
    result = evaluation.state_diagnostics([dict(student_trace=[a, b, b], teacher_trace=[a, c])], x[1:])
    assert result['diagnostic_teacher_coverage']['seen']['decisions'] == 1
    assert result['student_overlap_with_diagnostic_teacher']['seen'] == 1
    assert result['training_coverage']['student_states']['seen']['decisions'] == 2
    assert result['training_coverage']['teacher_states']['seen']['decisions'] == 1
    assert result['training_coverage']['teacher_states']['unseen']['decisions'] == 1


@pytest.mark.parametrize('mode', ['greedy', 'sampled'])
def test_logit_capture_and_offline_training_reference(tmp_path, monkeypatch, mode):
    dataset = tmp_path/'data'
    identity = data.collect_dataset(dataset)
    policy = Policy('original', 17)
    with torch.no_grad():
        for p in policy.parameters():
            p.zero_()
        policy.net[-1].bias[2] = math.log(5)
    original = evaluation.evaluate(policy, mode)
    py, cpu, npr, before = random.getstate(), torch.get_rng_state(), np.random.get_state(), state_hash(policy)
    events = []
    rollout = evaluation.rollout

    def observe(*args):
        result = rollout(*args)
        events.append('rollout')
        return result

    def load(path, expected):
        assert events == ['rollout']*4
        events.append('offline')
        return data.training_observations(path, expected)

    monkeypatch.setattr(evaluation, 'rollout', observe)
    monkeypatch.setattr(evaluation, 'training_observations', load)
    result = evaluation.evaluate(policy, mode, training_reference=(dataset, identity))
    assert events[-1] == 'offline'
    assert original['trials'] == result['trials'] and original['summary'] == result['summary']
    assert py == random.getstate() and torch.equal(cpu, torch.get_rng_state())
    np.testing.assert_equal(npr, np.random.get_state())
    assert policy.training and before == state_hash(policy)
    for source in ('student', 'teacher'):
        rows = [r for trial in result['trials'] for r in trial[source+'_trace']]
        scores = result['diagnostics']['training_coverage'][source+'_states']['all']
        assert scores['decisions'] == len(rows)
        for r in rows:
            assert r['argmax_action'] == 2 and r['argmax_agrees'] == (r['label'] == 2)
            assert r['executed_agrees'] == (r['action'] == r['label'])
            assert r['teacher_action_probability'] == pytest.approx(.5 if r['label'] == 2 else .1)
            assert r['top_two_logit_margin'] == pytest.approx(math.log(5))
            assert r['entropy_nats'] == pytest.approx(-.5*math.log(.5) - .5*math.log(.1))
        assert all(r['action'] == 2 for r in rows) == (mode == 'greedy')


def test_checkpoint_binding_and_wrong_artifact_rejected_before_rollout(tmp_path, monkeypatch):
    dataset = tmp_path/'data'
    identity = data.collect_dataset(dataset)
    with pytest.raises(ValueError, match='requires'):
        evaluation.evaluate_run(tmp_path/'missing', 'final', 'model', 'greedy')
    monkeypatch.setattr(evaluation, 'deployment_policy', lambda *a, **kw:
                        (Policy(), dict(dataset_sha256='wrong')))
    monkeypatch.setattr(evaluation, 'rollout', lambda *a: pytest.fail('unexpected rollout'))
    with pytest.raises(ValueError, match='checkpoint'):
        evaluation.evaluate_run(tmp_path/'wrong', 'final', 'model', 'greedy', dataset)
    with (dataset/'heldout.npz').open('ab') as stream:
        stream.write(b'invalid')
    with pytest.raises(ValueError, match='checksum'):
        data.training_observations(dataset, identity)


def test_audit_offline_and_consistency(tmp_path, monkeypatch):
    dataset, out = tmp_path/'data', tmp_path/'audit'
    identity = data.collect_dataset(dataset)
    monkeypatch.setattr(CareTask, 'initialize', lambda *a: pytest.fail('audit opened a world'))
    assert audit.audit_dataset(dataset, out) == identity
    result = json.loads((out/'audit.json').read_text())
    assert result['shared']['seed'] == 0 and result['combined']['conflicting_identities'] == 0
    for split in data.DEMO_SPLITS:
        info = result[split]
        assert info['families'] == 2 and info['geometry_seeds'] == 1
        assert info['teacher']['trials'] == 2 and len(info['by_condition']) == 2
        assert sum(info['actions'].values()) == info['teacher']['adult_decisions']
        assert info['movements'] + info['actions']['stay'] == info['teacher']['adult_decisions']
    x = torch.zeros(4, 12)
    x[3, 1] = -0.
    check = audit.label_consistency(x, torch.tensor([0, 1, 1, 0]))
    assert check['conflicting_identities'] == 1 and check['decisions_with_conflicting_labels'] == 3


def test_both_traces_keep_logit_alignment_across_worlds_and_maturation():
    policy = Policy('deep', 31)
    report = evaluation.evaluate(policy, 'sampled')
    for trial in report['trials']:
        for name in ('student_trace', 'teacher_trace'):
            rows = trial[name]
            x = torch.tensor([r['observation'] for r in rows])
            with torch.no_grad():
                z = policy(x).double()
            labels = torch.tensor([r['label'] for r in rows])
            prob = z.softmax(1)[torch.arange(len(rows)), labels]
            assert [r['teacher_action_probability'] for r in rows] == pytest.approx(
                prob.tolist(), abs=1e-6)
            assert [r['argmax_action'] for r in rows] == z.argmax(1).tolist()
