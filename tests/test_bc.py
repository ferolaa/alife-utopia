"""Synthetic optimization and tiny technical fixtures only. No study-world execution."""
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT)]
from bc import artifacts, data, evaluation, metrics, training
from bc.training import Config, Trainer
from experiments.behavioral_cloning import main
from v2.care_task import CareCondition, CareControl, CareTask
from v2.evaluation import state_hash
from v2.models import Policy, Uniform


FIXTURES = {'train': (9_000_101,), 'heldout': (9_000_102,), 'diagnostic': (9_000_103,)}


@pytest.fixture(autouse=True)
def guard(monkeypatch):
    initialize = CareTask.initialize

    def technical_only(self, seed, condition, split):
        assert split == 'technical' and (seed,) in FIXTURES.values()
        return initialize(self, seed, condition, split)

    monkeypatch.setattr(CareTask, 'initialize', technical_only)
    threads = torch.get_num_threads()
    yield
    torch.set_num_threads(threads)


@pytest.fixture
def tiny(monkeypatch):
    monkeypatch.setattr(data, 'SEEDS', FIXTURES.copy())
    monkeypatch.setattr(data, 'CONDITIONS', (CareCondition(4, 6., 4), CareCondition(8, 6., 0)))


def test_allocations_without_opening_worlds():
    seen = set()
    for split, start, size in [('train', 9_002_000, 16), ('heldout', 9_004_000, 6),
                               ('diagnostic', 9_006_000, 8)]:
        pairs = data.panel(split)
        assert len(pairs) == len(set(pairs)) == 18 * size
        seeds = {s for s, _ in pairs}
        assert seeds == set(range(start, start + size)) and not seeds & seen
        seen.update(seeds)
    for split in ('diagnostic', 'final_test'):
        with pytest.raises(ValueError):
            data.collect(split)


@pytest.mark.parametrize('wrong', [4_000_000, 4_543_210, 4_999_999, 3_000_300, 9_000_101, 9_000_102.])
def test_bad_seed_in_later_split_stops_before_collection(tiny, monkeypatch, wrong):
    monkeypatch.setitem(data.SEEDS, 'diagnostic', (wrong,))
    monkeypatch.setattr(CareTask, 'collect', lambda *a, **kw: pytest.fail('entered collector'))
    with pytest.raises(ValueError):
        data.collect('train')


def test_teacher_inputs_and_provenance(tiny, monkeypatch):
    observed = []
    original = CareControl.forward

    def capture(self, x):
        assert self.behavior == 'forage_care' and x.dtype == torch.float32 and x.shape[1] == 12
        observed.append(x.clone())
        return original(self, x)

    monkeypatch.setattr(CareControl, 'forward', capture)
    demos = data.collect('train')
    assert torch.equal(torch.cat(observed[:-1]), demos.x)  # final call checks the labels
    assert torch.equal(observed[-1], demos.x)
    assert torch.equal(demos.y, CareControl('forage_care')(demos.x).argmax(1))
    for i, (seed, condition) in enumerate(data.panel('train')):
        cfg, w, _ = CareTask().initialize(seed, condition, 'technical')
        w.rebuild_occupancy(cfg.crowding_radius)
        mask = demos.world == i
        assert torch.equal(demos.x[mask][0], torch.tensor(w.agents[0].sense(w, cfg)))
        assert (demos.agent[mask][0], demos.tick[mask][0]) == (0, 0)
        assert demos.worlds[i]['decisions'] == int(mask.sum())
    assert set(demos.agent.tolist()) == {0, 1}
    assert int(demos.tick[demos.agent == 1].min()) == 59
    demos.y[0] = 5
    with pytest.raises(ValueError, match='teacher'):
        demos.validate('train')


def test_observation_only_teacher_is_batch_and_context_independent():
    x = torch.zeros(4, 12)
    x[:, [0, 2, 9, 11]] = torch.tensor([1., .5, -1., .05])
    x[:, 3] = torch.tensor([.399, .4, .1, .6])
    x[2, 2] = 0.
    x[3, 11] = 0.
    assert evaluation.teacher_labels(x) == [3, 4, 3, 3]
    assert evaluation.teacher_labels(x[[3, 1, 0, 2, 0]]) == [3, 4, 3, 3, 3]
    assert [evaluation.teacher_labels(row[None])[0] for row in x] == [3, 4, 3, 3]


def test_deterministic_collection_and_artifact_guards(tiny, tmp_path):
    a, b = tmp_path/'a', tmp_path/'b'
    first = main(['collect', '--out', str(a)])
    assert first == main(['collect', '--out', str(b)])
    identity, splits = data.load_dataset(a)
    assert identity == first
    meta = json.loads((a/'dataset.json').read_text())
    assert meta['heldout_overlap']['rows'] == len(splits['heldout'].y)
    assert sum(meta['splits']['train']['classes'].values()) == len(splits['train'].y)
    assert torch.equal(splits['train'].x, data.load_dataset(b)[1]['train'].x)
    assert splits['train'].worlds[0]['world_seed'] != splits['heldout'].worlds[0]['world_seed']
    with pytest.raises(ValueError, match='split'):
        splits['heldout'].validate('train')
    with pytest.raises(FileExistsError):
        data.collect_dataset(a)
    with pytest.raises(ValueError, match='outside'):
        data.collect_dataset(ROOT/'results'/'never-create-bc')
    with (a/'train.npz').open('ab') as stream:
        stream.write(b'bad')
    with pytest.raises(ValueError, match='checksum'):
        data.load_dataset(a)
    path = b/'dataset.json'
    info = json.loads(path.read_text())
    info['splits']['heldout']['worlds'][0]['world_seed'] += 1
    path.write_text(json.dumps(info))
    with pytest.raises(ValueError, match='metadata'):
        data.load_dataset(b)


def test_exact_overlap_repetitions_neighbours_and_empty_classes():
    x = torch.zeros(2, 12)
    x[:, 0] = .5
    z = x.repeat(2, 1)
    z[1, 0] = torch.nextafter(z[1, 0], torch.tensor(1.))
    z[2, 1] = -0.
    seen, info = metrics.overlap(x, z)
    assert seen.tolist() == [True, False, False, True]
    assert (info['unique_seen'], info['unique_unseen'], info['seen']) == (1, 2, 2)
    with pytest.raises(ValueError):
        metrics.overlap(x, z.double())
    policy = Policy()
    sample = SimpleNamespace(x=z, y=torch.tensor([1, 2, 3, 4]))
    out = training.score(policy, sample, metrics.conflict_targets(z), seen)
    losses = F.cross_entropy(policy(z), sample.y, reduction='none')
    for name, mask in [('seen', seen), ('unseen', ~seen)]:
        assert out[name]['cross_entropy'] == pytest.approx(float(losses[mask].detach().mean()))
        assert out[name]['n'] == 2
    empty = metrics.classification(torch.tensor([], dtype=torch.long), torch.tensor([], dtype=torch.long))
    assert empty['accuracy'] is empty['per_action']['stay']['recall'] is None


def test_confusion_movement_and_conflicting_goals():
    y, p = torch.tensor([0, 1, 1, 3, 4]), torch.tensor([1, 1, 0, 4, 4])
    r = metrics.classification(y, p)
    assert r['correct'] == 2 and r['confusion'][3][4] == 1
    assert r['per_action']['north'] == dict(support=2, predicted=2, correct=1, precision=.5, recall=.5)
    assert r['per_action']['east']['precision'] is None
    assert r['movement'] == dict(teacher_moves=4, predicted_moves=4, both_move=3,
                                  move_precision=.75, move_recall=.75, correct_direction=2, accuracy=.5)
    x = torch.zeros(5, 12)
    x[:, [0, 2, 9, 11]] = torch.tensor([1., .3, -1., .1])
    x[0, 11] = 0  # no pup
    x[1, 9] = 1   # same direction
    x[2, 9] = 0   # stay for care
    c = metrics.conflict_report(metrics.conflict_targets(x), torch.tensor([0, 3, 0, 3, 4]), p)
    assert c['all']['n'] == 3 and c['all']['correct'] == 2
    assert c['both_require_movement']['goal_confusion'] == [[0, 1, 0], [0, 1, 0], [0, 0, 0]]


def synthetic(n):
    x = torch.randn(n, 12, generator=torch.Generator().manual_seed(17))
    return SimpleNamespace(x=x, y=torch.arange(n) % 6)


@pytest.mark.parametrize('architecture,size', [('original', 234), ('deep', 5382)])
def test_actual_update_matches_manual_ce_gradient_and_adam(architecture, size):
    s = synthetic(13)
    trainer = Trainer(Config(architecture, 7), 'synthetic')
    model = Policy(architecture, 7)
    assert sum(p.numel() for p in model.parameters()) == size
    assert state_hash(trainer.policy) == state_hash(model)
    opt = torch.optim.Adam(model.parameters(), lr=.003)
    z = model(s.x)
    manual = (z.logsumexp(1) - z[torch.arange(len(s.y)), s.y]).mean()
    assert torch.allclose(manual, F.cross_entropy(z, s.y))
    grad = (z.softmax(1) - F.one_hot(s.y, 6)) / len(s.y)
    z.backward(grad.detach())
    opt.step()
    trainer.step(s.x, s.y)
    for actual, expected in zip(trainer.policy.parameters(), model.parameters()):
        torch.testing.assert_close(actual.grad, expected.grad, atol=1e-7, rtol=1e-5)
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize('architecture', ['original', 'deep'])
def test_shuffle_tail_checkpoint_resume_and_source_checks(tmp_path, architecture, monkeypatch):
    s = synthetic(513)
    a = Trainer(Config(architecture, 12, 94), 'synthetic')
    initial = torch.get_rng_state()
    batches = []
    handle = a.policy.register_forward_pre_hook(lambda m, args: batches.append(args[0]))
    a.step(s.x, s.y)
    handle.remove()
    expected = torch.randperm(513, generator=torch.Generator().manual_seed(94))
    assert torch.equal(torch.cat(batches), s.x[expected])
    assert [len(b) for b in batches] == [256, 256, 1]
    path = tmp_path/'epoch.pt'
    checksum = a.checkpoint(path)
    b = Trainer.restore(path, checksum, 'synthetic')
    a.step(s.x, s.y)
    b.step(s.x, s.y)
    assert a.epoch == b.epoch == 2 and a.updates == b.updates == 6
    assert torch.equal(initial, torch.get_rng_state())
    assert state_hash(a.policy) == state_hash(b.policy)
    torch.testing.assert_close(a.optimizer.state_dict(), b.optimizer.state_dict(), rtol=0, atol=0)
    assert torch.equal(a.generator.get_state(), b.generator.get_state())
    with pytest.raises(FileExistsError):
        a.checkpoint(path)
    with pytest.raises(ValueError, match='dataset'):
        Trainer.restore(path, checksum, 'foreign')
    with pytest.raises(ValueError, match='checksum'):
        Trainer.restore(path, 'bad', 'synthetic')
    current = artifacts.provenance()
    assert 'src/bc/training.py' in current['source_sha256']
    monkeypatch.setattr(artifacts, 'provenance', lambda: dict(current, source_sha256={}))
    with pytest.raises(ValueError, match='source'):
        Trainer.restore(path, checksum, 'synthetic')


def test_fixed_schedule_and_deployment_cli(tiny, tmp_path, monkeypatch):
    # All 41 boundaries, just one seven-row artificial minibatch per epoch.
    run = tmp_path/'synthetic'
    fit, heldout = synthetic(7), synthetic(4)
    heldout.x[0] += 1.
    monkeypatch.setattr(training, 'load_dataset',
                        lambda path: ('synthetic', dict(train=fit, heldout=heldout)))
    step = Trainer.step

    def train_only(self, x, y):
        assert x is fit.x and y is fit.y
        step(self, x, y)

    monkeypatch.setattr(Trainer, 'step', train_only)
    final = main(['train', '--data', 'synthetic', '--architecture', 'original',
                  '--seed', '8', '--out', str(run)])
    rows = [json.loads(line) for line in (run/'learning.jsonl').read_text().splitlines()]
    assert [r['epoch'] for r in rows] == list(range(41))
    assert [r['updates'] for r in rows] == list(range(41))
    assert all(r['train']['all']['n'] == 7 and r['heldout']['unseen']['n'] >= 1 for r in rows)
    assert len(list(run.glob('*.pt'))) == 41 and (run/'curves.png').stat().st_size > 100
    for row in rows:
        assert artifacts.sha256(run/f"epoch-{row['epoch']:02d}.pt") == row['checkpoint_sha256']
    trained, meta = training.deployment_policy(run)
    assert final == meta['checkpoint_sha256'] and meta['epoch'] == 40
    assert state_hash(trained) == rows[40]['policy_sha256']
    initial, info = training.deployment_policy(run, untrained=True)
    assert state_hash(initial) == state_hash(Policy('original', 8)) and info['epoch'] == 0
    monkeypatch.setattr(training, 'load_dataset', lambda *a: pytest.fail('demos at deployment'))
    # This fixture has no on-disk dataset. Supply only its synthetic coverage reference.
    monkeypatch.setattr(evaluation, 'verify_dataset', lambda path, identity: (identity, {}))
    monkeypatch.setattr(evaluation, 'training_observations', lambda path, identity: fit.x)
    restored = Trainer.restore(run/'epoch-40.pt', final, 'synthetic')
    with pytest.raises(ValueError, match='epoch'):
        restored.step(fit.x, fit.y)
    for role, mode in [('untrained', 'sampled'), ('final', 'greedy')]:
        out = tmp_path/role
        main(['evaluate', '--run', str(run), '--out', str(out), '--policy', role, '--mode', mode,
              '--data', 'synthetic'])
        report = json.loads((out/'evaluation.json').read_text())
        assert json.loads((out/'complete.json').read_text())['evaluation.json'] == artifacts.sha256(
            out/'evaluation.json')
        assert report['epoch'] == (40 if role == 'final' else 0)
        assert report['role'] == role and report['mode'] == mode
        assert report['summary']['trials'] == 2
    with (run/'learning.jsonl').open('a') as stream:
        stream.write('\n')
    with pytest.raises(ValueError, match='log'):
        training.deployment_policy(run)


def test_invalid_logits_fail_before_greedy_action_and_restore_mode(tiny):
    policy = Policy()
    with torch.no_grad():
        policy.net[-1].bias[1] = float('nan')
    with pytest.raises(ValueError, match='nonfinite'):
        evaluation.evaluate(policy, 'greedy')
    assert policy.training


def test_frozen_context_detects_weight_mutation():
    policy = Policy().eval()
    with pytest.raises(RuntimeError, match='changed'):
        with artifacts.frozen(policy):
            policy.net[0].bias.add_(1)
    assert not policy.training


@pytest.mark.parametrize('mode', ['sampled', 'greedy'])
def test_autonomous_actions_frozen_and_label_independent(tiny, mode, monkeypatch):
    policy = Policy('deep', 9)
    policy.train()
    before = state_hash(policy)
    py, cpu, np_state = random.getstate(), torch.get_rng_state(), np.random.get_state()
    raw = evaluation.evaluate(policy, mode)
    assert policy.training and before == state_hash(policy)
    assert all(p.grad is None for p in policy.parameters())
    assert torch.equal(cpu, torch.get_rng_state()) and py == random.getstate()
    np.testing.assert_equal(np.random.get_state(), np_state)

    # Compare against bare v2 trajectories, with no diagnostic code in the loop.
    for r, (seed, condition) in zip(raw['trials'], data.panel('diagnostic'), strict=True):
        actor = policy if mode == 'sampled' else evaluation.Greedy(policy)
        ep = CareTask().collect(actor, seed, condition, split='technical')
        actions = [t.action for t in ep.transitions]
        assert [row['action'] for row in r['student_trace']] == actions
        if mode == 'greedy':
            assert policy(data.observations(ep.transitions)).argmax(1).tolist() == actions
        assert r['student_states']['first_disagreement'] == r['teacher_states']['first_disagreement']
        assert r['student_states']['decisions'] == ep.decisions
        assert r['teacher_states']['decisions'] == len(r['teacher_trace'])

    # Poison every diagnostic label. Also assert no teacher forward pass until
    # all neural worlds have completed (even those that ended in extinction).
    completed = []
    rollout = evaluation.rollout
    forward = CareControl.forward

    def watch(task, actor, seed, condition):
        ep = rollout(task, actor, seed, condition)
        if not isinstance(actor, CareControl):
            completed.append(condition)
        return ep

    def check(self, x):
        assert completed == list(data.CONDITIONS)
        return forward(self, x)

    monkeypatch.setattr(evaluation, 'rollout', watch)
    monkeypatch.setattr(CareControl, 'forward', check)
    monkeypatch.setattr(evaluation, 'teacher_labels', lambda x: [5] * len(x))
    altered = evaluation.evaluate(policy, mode)
    for a, b in zip(raw['trials'], altered['trials'], strict=True):
        assert all(t['label'] == 5 for t in b['student_trace'])
        for left, right in zip(a['student_trace'], b['student_trace'], strict=True):
            # Only the label and statistics conditioned on that label can change.
            for key in left.keys() - {'label', 'executed_agrees', 'argmax_agrees',
                                      'teacher_action_probability'}:
                assert left[key] == right[key]
        for key in ('independent', 'joint_survival', 'parent_feeds', 'care_ticks', 'action_counts'):
            assert a[key] == b[key]


def test_teacher_and_uniform_controls_and_paired_inference(tiny, tmp_path):
    for role in ('teacher', 'uniform'):
        out = tmp_path/role
        result = main(['evaluate', '--policy', role, '--out', str(out)])
        assert result['trials'] == 2
        if role == 'teacher':
            for key in ('teacher_states', 'student_states', 'paired_actions'):
                assert result[key]['agreement'] == 1 and result[key]['reagreement_per_disagreement'] is None
        else:
            assert result['student_states']['matches'] < result['adult_decisions']
    actor = Uniform().eval()
    ep = data.rollout(CareTask(), actor, FIXTURES['diagnostic'][0], data.CONDITIONS[0])
    assert evaluation.actions_on_teacher_states(actor, ep, data.observations(ep.transitions)) == [
        t.action for t in ep.transitions]
    assert evaluation.evaluate(actor, 'sampled') == evaluation.evaluate(actor, 'sampled')
    assert not actor.training


def test_later_matching_other_actor_is_not_reagreement():
    rows = [dict(agent=a, tick=t, action=p, label=0) for a, t, p in
            [(0, 58, 0), (0, 59, 1), (1, 59, 0), (0, 60, 2), (0, 61, 0)]]
    dead = evaluation.agreement(rows[:3])
    assert dead['first_disagreement']['tick'] == 59 and dead['first_reagreement_tick'] is None
    assert dead['later_decisions'] == 0
    recover = evaluation.agreement(rows)
    assert recover['later_decisions'] == 2 and recover['first_reagreement_tick'] == 61
    totals = evaluation.pooled_agreement([dead, recover, evaluation.agreement(rows[:1])])
    assert totals['agreement'] == 6/9 and totals['disagreement_fraction'] == 2/3
    assert totals['reagreement_per_disagreement'] == .5 and totals['reagreement_per_opportunity'] == 1


def parent_trace(start, pattern):
    """One parental action per tick, '=' agrees with that tick's label and '!' differs."""
    return [dict(agent=0, tick=t, label=t % 5, action=t % 5 if mark == '=' else 5)
            for t, mark in enumerate(pattern, start)]


@pytest.mark.parametrize('start,pattern,first,recovery', [
    (0, '!===!===', 0, 3),            # earliest completion, keep the first run
    (0, '==!==!===', 2, 8),           # reset after two matches
    (5, '!==!==!==!=', 5, None),      # many matches, never three in a row
    (0, '!!!!!!!!===', 0, 10),         # last allowed completion
    (0, '!!!!!!!!!===', 0, None),      # third match at +11, no moving window
    (88, '=!!!!!!!!===', 89, 99),      # last eligible first disagreement
])
def test_parental_recovery_window(start, pattern, first, recovery):
    r = evaluation.parental_recovery(parent_trace(start, pattern), None)
    assert r == dict(first_disagreement_tick=first, eligible=True, horizon_censored=False,
                     recovered=recovery is not None, recovery_tick=recovery)


@pytest.mark.parametrize('first', [90, 96, 99])
def test_late_parental_disagreement_is_horizon_censored_even_with_matches(first):
    r = evaluation.parental_recovery(parent_trace(first, '!' + '=' * (99 - first)), None)
    assert r == dict(first_disagreement_tick=first, eligible=False, horizon_censored=True,
                     recovered=None, recovery_tick=None)


def test_only_parental_actions_count_and_missing_ticks_break_streaks():
    pups = [dict(agent=1, tick=t, label=0, action=int(t == 59)) for t in range(59, 70)]
    parents = parent_trace(59, '==!===')
    rows = sorted(parents + pups, key=lambda r: r['tick'])
    assert evaluation.agreement(rows)['first_disagreement']['tick'] == 59
    result = evaluation.parental_recovery(rows, None)
    assert result['first_disagreement_tick'] == 61 and result['recovery_tick'] == 64
    assert not evaluation.parental_recovery([r for r in rows if r['tick'] != 63], None)['recovered']
    missed = parent_trace(61, '!==') + parent_trace(65, '=')
    assert not evaluation.parental_recovery(missed + pups, None)['recovered']
    for trace in ([], pups, parents[:2] + pups):
        r = evaluation.parental_recovery(trace, None)
        assert r == dict(first_disagreement_tick=None, eligible=False, horizon_censored=False,
                         recovered=None, recovery_tick=None)


@pytest.mark.parametrize('death,expected', [(61, False), (62, False), (63, False),
                                             (64, True), (65, True)])
def test_parental_death_keeps_eligible_denominator(death, expected):
    # Death clock counts completed ticks. The third matching action is at tick 63.
    rows = parent_trace(60, '!====')[:death - 60]
    rows.extend(dict(agent=1, tick=t, action=1, label=1) for t in range(death, 71))
    r = evaluation.parental_recovery(rows, death)
    assert r['eligible'] and r['recovered'] is expected
    assert r['recovery_tick'] == (63 if expected else None)
    assert evaluation.pooled_parental_recovery([r])['eligible_trials'] == 1


def test_parental_recovery_denominator_and_empty_rate():
    excluded = [evaluation.parental_recovery(parent_trace(90, '!==='), None),
                evaluation.parental_recovery(parent_trace(0, '==='), 3)]
    assert evaluation.pooled_parental_recovery(excluded)['recovery_rate'] is None
    records = excluded + [evaluation.parental_recovery(parent_trace(89, '!'), 90),
                          evaluation.parental_recovery(parent_trace(0, '!===!'), 5),
                          evaluation.parental_recovery(parent_trace(0, '!!!!!!!!!!!'), None)]
    assert evaluation.pooled_parental_recovery(records) == dict(
        trials=5, eligible_trials=3, recovered_trials=1, non_recovered_trials=2,
        horizon_censored_trials=1, no_disagreement_trials=1, recovery_rate=1/3)


def test_recovery_uses_student_labels_and_is_independent_of_joint_survival(tiny, monkeypatch):
    ep = data.rollout(CareTask(), CareControl('fixed_care'), FIXTURES['diagnostic'][0],
                      data.CONDITIONS[1])
    # Identical paired trajectories. Only the offline labels on visited states differ.
    labels = [t.action for t in ep.transitions]
    labels[0] = (labels[0] + 1) % 6
    monkeypatch.setattr(evaluation, 'teacher_labels', lambda x: labels)
    recovered = evaluation.trial(ep, ep, CareControl('fixed_care'))
    assert recovered['paired_actions']['agreement'] == 1
    assert recovered['student_states']['first_reagreement_tick'] == 1
    assert recovered['parental_recovery']['recovery_tick'] == 3
    assert not recovered['joint_survival']
    # A disagreement on the fatal parental action leaves no chance to recover.
    labels[:] = [t.action for t in ep.transitions]
    fatal = ep.metrics['parent_death_tick'] - 1
    labels[fatal] = (labels[fatal] + 1) % 6
    failed = evaluation.trial(ep, ep, CareControl('fixed_care'))
    assert failed['parental_recovery']['first_disagreement_tick'] == fatal
    assert failed['parental_recovery']['recovered'] is False
    summary = evaluation.summarize([recovered, failed])
    assert summary['parental_recovery']['eligible_trials'] == 2
    assert summary['parental_recovery']['recovery_rate'] == .5
    assert summary['joint_survival_fraction'] == 0


def test_intervening_sampled_evaluation_preserves_training_order_and_next_update(tiny):
    a = Trainer(Config('original', 11), 'synthetic')
    b = Trainer(Config('original', 11), 'synthetic')
    assert a.config.shuffle_seed == 1729
    s = synthetic(257)
    for trainer in (a, b):
        trainer.step(s.x, s.y)
    evaluation.evaluate(a.policy, 'sampled')
    assert torch.equal(a.generator.get_state(), b.generator.get_state())
    for trainer in (a, b):
        trainer.step(s.x, s.y)
    assert state_hash(a.policy) == state_hash(b.policy)
    torch.testing.assert_close(a.optimizer.state_dict(), b.optimizer.state_dict(), rtol=0, atol=0)


def test_actual_denominators_after_parent_death_pup_death_and_extinction(tiny):
    # Fixed actions on technical worlds; the energy-6 parent at the feeder
    # survives and the distant pup dies. At home both die without food.
    class Stay(torch.nn.Module):
        def forward(self, x):
            return torch.zeros(len(x), 6)  # argmax tie

    result = evaluation.evaluate(Stay(), 'greedy')
    fed, extinct = result['trials']
    assert fed['parent_alive'] and not fed['independent'] and fed['parent_feeds'] > 0
    assert extinct['extinct'] and extinct['absorbing_ticks'] > 0
    assert all(t['outcome_followup_ticks'] == 100 for t in result['trials'])
    s = result['summary']
    assert s['trials'] == 2 and s['parent_survival_fraction'] == .5
    assert s['joint_survival_fraction'] == s['independence_fraction'] == 0
    assert s['posthumous_per_independent'] is None
    assert s['attendance_fraction'] == s['attended_ticks'] / (fed['care_ticks'] + extinct['care_ticks'])
    assert s['parent_feeds_per_at_risk_tick'] == fed['parent_feeds'] / (100 + extinct['parent_at_risk_ticks'])
    assert s['pup_feeds_per_adult_decision'] is None


def test_independence_partition_and_joint_endpoint(tiny, monkeypatch):
    monkeypatch.setattr(data, 'CONDITIONS', (CareCondition(4, 12., 0), CareCondition(4, 20., 0)))
    fixed = evaluation.evaluate(CareControl('fixed_care'), 'greedy')['summary']
    assert fixed['independent'] == 2 and fixed['parent_alive_at_independence'] == 1
    assert fixed['posthumous_independence'] == 1 and fixed['posthumous_per_independent'] == .5
    assert fixed['parent_alive'] == fixed['joint_survival'] == 0
    ep = data.rollout(CareTask(), CareControl('fixed_care'), FIXTURES['diagnostic'][0],
                      data.CONDITIONS[0])
    for independent, parent, pup, joint in [(True, True, True, True), (False, True, True, False),
                                            (True, True, False, False), (True, False, True, False)]:
        ep.metrics.update(independent=independent, parent_alive=parent, pup_alive=pup)
        assert evaluation.trial(ep, ep, Uniform())['joint_survival'] is joint
