"""Frozen autonomous rollouts followed by offline imitation diagnostics."""
from itertools import groupby

import torch
from torch import nn

from v2.care_task import CareControl, CareTask, summarize_care
from v2.models import Policy, Uniform
from .artifacts import check_provenance, frozen, new_output, provenance, sha256, write_json
from .coverage import coverage, record_predictions
from .data import TEACHER, observations, panel, rollout, training_observations, verify_dataset
from .metrics import conflict_targets, diagnostics, overlap, rate
from .training import deployment_policy


class LogitRecorder(nn.Module):
    """Pass through the original actor output without sampling or altering logits."""

    def __init__(self, policy):
        super().__init__()
        self.policy = policy
        self.batches = []

    def forward(self, x):
        logits = self.policy(x)
        self.batches.append(logits.detach().clone())
        return logits


class Greedy(nn.Module):
    """Pass point masses to the unchanged categorical v2 collector."""

    def __init__(self, policy):
        super().__init__()
        self.policy = policy

    def forward(self, x):
        logits = self.policy(x)
        if not torch.isfinite(logits).all():
            raise ValueError('nonfinite deployment logits')
        # exp(-1000) is exactly zero in float32. argmax takes the first tie.
        return torch.full_like(logits, -1000.).scatter_(1, logits.argmax(1, keepdim=True), 0.)


def teacher_labels(x):
    return CareControl(TEACHER)(x).argmax(1).tolist()


def actions_on_teacher_states(actor, episode, x):
    """Replay only inference, with the same batches and local RNG as v2.collect."""
    rng = torch.Generator().manual_seed(episode.action_seed)
    predictions = []
    for _, group in groupby(episode.transitions, key=lambda t: t.tick):
        start = len(predictions)
        count = sum(1 for _ in group)
        logits = actor(x[start:start + count])
        picks = torch.multinomial(logits.log_softmax(-1).exp(), 1, generator=rng)
        predictions.extend(picks.flatten().tolist())
    return predictions


def agreement(rows):
    """Descriptive single-match agreement for either actor, separate from parental recovery."""
    matches = sum(r['action'] == r['label'] for r in rows)
    first = next((r for r in rows if r['action'] != r['label']), None)
    later = [r for r in rows if first and r['agent'] == first['agent'] and r['tick'] > first['tick']]
    returns = [r['tick'] for r in later if r['action'] == r['label']]
    return dict(decisions=len(rows), matches=matches, agreement=rate(matches, len(rows)),
                first_disagreement=None if first is None else
                {k: first[k] for k in ('tick', 'agent', 'action', 'label')},
                later_decisions=len(later), later_matches=len(returns),
                first_reagreement_tick=returns[0] if returns else None)


def pooled_agreement(records):
    totals = {k: sum(r[k] for r in records)
              for k in ('decisions', 'matches', 'later_decisions', 'later_matches')}
    n = len(records)
    diverged = sum(r['first_disagreement'] is not None for r in records)
    opportunities = sum(r['later_decisions'] > 0 for r in records)
    returned = sum(r['first_reagreement_tick'] is not None for r in records)
    return dict(totals, trials=n, agreement=rate(totals['matches'], totals['decisions']),
                reagreement_definition='single_later_match_by_first_diverging_actor',
                trials_with_disagreement=diverged, trials_with_later_decisions=opportunities,
                trials_with_reagreement=returned, disagreement_fraction=rate(diverged, n),
                reagreement_per_disagreement=rate(returned, diverged),
                reagreement_per_opportunity=rate(returned, opportunities),
                later_agreement=rate(totals['later_matches'], totals['later_decisions']))


def parental_recovery(rows, parent_death_tick):
    """Three successive matches on the parent's own visited states within ten ticks."""
    # Death is recorded in completed ticks. The fatal action has already executed
    # at zero-based tick parent_death_tick - 1. There are no later opportunities.
    matches = {r['tick']: r['action'] == r['label'] for r in rows
               if r['agent'] == 0 and (parent_death_tick is None or r['tick'] < parent_death_tick)}
    first = min((tick for tick, match in matches.items() if not match), default=None)
    eligible = first is not None and first < 90
    recovery_tick = None
    if eligible:
        streak = 0
        # Stay anchored to the first disagreement. Missing ticks break a run.
        for tick in range(first + 1, first + 11):
            streak = streak + 1 if matches.get(tick, False) else 0
            if streak == 3:
                recovery_tick = tick
                break
    return dict(first_disagreement_tick=first, eligible=eligible,
                horizon_censored=first is not None and first >= 90,
                recovered=(recovery_tick is not None) if eligible else None,
                recovery_tick=recovery_tick)


def pooled_parental_recovery(records):
    eligible = sum(r['eligible'] for r in records)
    recovered = sum(r['recovered'] is True for r in records)
    return dict(trials=len(records), eligible_trials=eligible, recovered_trials=recovered,
                non_recovered_trials=eligible - recovered, recovery_rate=rate(recovered, eligible),
                horizon_censored_trials=sum(r['horizon_censored'] for r in records),
                no_disagreement_trials=sum(r['first_disagreement_tick'] is None for r in records))


def trace(episode, x, actions, labels):
    return [dict(tick=t.tick, agent=t.agent, observation=obs, action=a, label=y)
            for t, obs, a, y in zip(episode.transitions, x.tolist(), actions, labels, strict=True)]


def trial(student, expert, actor):
    m = student.metrics
    if (student.initial_hash != expert.initial_hash or student.world_seed != expert.world_seed
            or student.action_seed != expert.action_seed
            or m['initial_conditions'] != expert.metrics['initial_conditions']):
        raise RuntimeError('different initial families')
    x, ref = observations(student.transitions), observations(expert.transitions)
    visited = trace(student, x, [t.action for t in student.transitions], teacher_labels(x))
    reference = trace(expert, ref, actions_on_teacher_states(actor, expert, ref),
                      [t.action for t in expert.transitions])
    # A separate comparison of actual trajectories. Their physical states can
    # differ after divergence even at the same (tick, actor).
    by_key = {(r['tick'], r['agent']): r['label'] for r in reference}
    paired = [dict(r, label=by_key[(r['tick'], r['agent'])]) for r in visited
              if (r['tick'], r['agent']) in by_key]
    return dict(world_seed=student.world_seed, action_seed=student.action_seed,
                initial_hash=student.initial_hash, **m,
                joint_survival=m['independent'] and m['parent_alive'] and m['pup_alive'],
                parental_recovery=parental_recovery(visited, m['parent_death_tick']),
                student_states=agreement(visited), teacher_states=agreement(reference),
                paired_actions=agreement(paired), student_trace=visited, teacher_trace=reference)


def summarize(trials):
    result = summarize_care(trials)
    n = len(trials)
    joint = sum(t['joint_survival'] for t in trials)
    pup_actions = sum(t['pup_adult_decisions'] for t in trials)
    result.update(joint_survival=joint, joint_survival_fraction=rate(joint, n),
                  parental_recovery=pooled_parental_recovery([t['parental_recovery'] for t in trials]),
                  pup_survival_fraction=rate(result['pup_alive'], n),
                  posthumous_fraction=rate(result['posthumous_independence'], n),
                  posthumous_per_independent=rate(result['posthumous_independence'], result['independent']),
                  pup_adult_decisions=pup_actions,
                  parent_adult_decisions=sum(t['parent_adult_decisions'] for t in trials),
                  pup_feeds_per_adult_decision=rate(result['pup_feeds'], pup_actions))
    for key in ('student_states', 'teacher_states', 'paired_actions'):
        result[key] = pooled_agreement([t[key] for t in trials])
    return result


def state_diagnostics(trials, training_x=None):
    def tensors(rows):
        return (torch.tensor([r['observation'] for r in rows], dtype=torch.float32),
                torch.tensor([r['label'] for r in rows]), torch.tensor([r['action'] for r in rows]))

    student = [r for t in trials for r in t['student_trace']]
    teacher = [r for t in trials for r in t['teacher_trace']]
    x, truth, actions = tensors(student)
    ref, y, predictions = tensors(teacher)
    mask, counts = overlap(ref, x)
    result = dict(student_overlap_with_diagnostic_teacher=counts,
                  diagnostic_teacher_coverage=coverage(ref, student),
                  student_states=diagnostics(truth, actions, conflict_targets(x), seen=mask),
                  teacher_states=diagnostics(y, predictions, conflict_targets(ref)))
    if training_x is not None:
        result['training_coverage'] = dict(student_states=coverage(training_x, student),
                                           teacher_states=coverage(training_x, teacher))
    return result


def evaluate(policy, mode, *, training_reference=None):
    if mode not in ('greedy', 'sampled'):
        raise ValueError('invalid deployment mode')
    task = CareTask()
    worlds = panel('diagnostic')
    with frozen(policy) as before:
        recorder = LogitRecorder(policy) if isinstance(policy, Policy) else None
        actor = recorder if recorder is not None else policy
        if mode == 'greedy':
            actor = Greedy(actor)
        # No demonstrations, teacher labels, or expert trajectories enter this loop.
        episodes = [rollout(task, actor, seed, condition) for seed, condition in worlds]
        if recorder is not None:
            student_batches, recorder.batches = recorder.batches, []
        teacher = CareControl(TEACHER).eval()
        trials = [trial(ep, rollout(task, teacher, seed, condition), actor)
                  for ep, (seed, condition) in zip(episodes, worlds, strict=True)]
        if recorder is not None:
            for name, batches in [('student_trace', student_batches), ('teacher_trace', recorder.batches)]:
                record_predictions([r for t in trials for r in t[name]], torch.cat(batches))
    # Decode training inputs only once both trajectory sets are complete.
    training_x = training_observations(*training_reference) if training_reference is not None else None
    return dict(panel='diagnostic', mode=mode, policy_class=type(policy).__name__, policy_sha256=before,
                expert=TEACHER, summary=summarize(trials), diagnostics=state_diagnostics(trials, training_x),
                trials=trials)


def evaluate_run(output, role, run=None, mode=None, dataset=None):
    metadata = {}
    if role in ('final', 'untrained'):
        if run is None or dataset is None or mode not in ('greedy', 'sampled'):
            raise ValueError('neural evaluation requires a run, dataset and deployment mode')
        policy, metadata = deployment_policy(run, untrained=role == 'untrained')
    elif role in ('teacher', 'uniform') and run is None and mode is None:
        policy = Uniform() if role == 'uniform' else CareControl(TEACHER)
        mode = 'sampled'  # Teacher logits are a point mass.
    else:
        raise ValueError('teacher and uniform controls take neither run nor mode')
    reference = None
    if dataset is not None:
        identity, _ = verify_dataset(dataset, metadata.get('dataset_sha256'))
        reference = (dataset, identity)
        metadata['coverage_dataset_sha256'] = identity
    output = new_output(output)
    source = provenance()
    result = evaluate(policy, mode, training_reference=reference)
    check_provenance(source)
    path = output/'evaluation.json'
    write_json(path, dict(provenance=source, role=role, **metadata, **result))
    write_json(output/'complete.json', {path.name: sha256(path)})
    return result['summary']
