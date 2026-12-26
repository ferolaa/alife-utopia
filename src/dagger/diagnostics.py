"""Diagnostic panels only. Cache one expert reference, and score after autonomous rollout."""
from time import perf_counter

import numpy as np
import torch

from bc.artifacts import frozen
from bc.audit import geometry
from bc.coverage import coverage, record_predictions
from bc.data import TEACHER
from bc.evaluation import (Greedy, LogitRecorder, agreement, parental_recovery, state_diagnostics,
                           summarize, trial)
from v2.care_task import CareControl
from v2.evaluation import state_hash
from v2.models import Policy, Uniform

from .campaign import checkpoint_key, cost
from .design import METHODS
from .rollouts import Panel, collect_panel
from .storage import pack, unpack

EXPERT = 'diagnostic/expert'
UNIFORM = 'diagnostic/uniform'


def evaluation_keys(plan):
    """Yield all neural panels exactly once. Shared checkpoints use a common key."""
    for a, seed in plan.pairs():
        for method in METHODS:
            for i in ((0, 8, 16, 24, 32, 40) if method == 'fixed' else (16, 24, 32, 40)):
                key = checkpoint_key(a, seed, method, i)
                for mode in (('greedy', 'sampled') if i in (0, 40) else ('greedy',)):
                    yield f'diagnostic/{key}/{mode}', (a, seed, method, i, mode)


def by_direction(trials):
    directions = [geometry(t)['direction'] for t in trials]
    result = {}
    for category in ('north', 'south', 'east', 'west', 'non_east'):
        group = [t for d, t in zip(directions, trials, strict=True)
                 if (d != 'east' if category == 'non_east' else d == category)]
        result[category] = dict(geometries=len({w['world_seed'] for w in group}),
                                families=len(group), outcomes=summarize(group) if group else None)
    return result


def report(trials, original, complete):
    student = [r for t in trials for r in t['student_trace']]
    expert = [r for t in trials for r in t['teacher_trace']]
    results = state_diagnostics(trials)
    for name, x in [('original_training', original), ('model_training', complete)]:
        results[name] = dict(student_states=coverage(x, student), teacher_states=coverage(x, expert))
    return dict(summary=summarize(trials), by_orientation=by_direction(trials), diagnostics=results,
                families=[{k: v for k, v in t.items() if k in (
                    'world_seed', 'condition', 'initial_hash', 'joint_survival', 'parental_recovery',
                    'student_states', 'teacher_states', 'paired_actions')} |
                    dict(orientation=geometry(t)['direction']) for t in trials])


def score_panel(policy, mode, panel, reference, original, complete):
    """Save all numeric trace columns once. Teacher inputs/actions live in the shared panel."""
    neural = isinstance(policy, Policy)
    arrays = panel.arrays.copy()
    with frozen(policy):
        if panel is reference:
            # Expert control is also the reference. No redundant steering or rescoring.
            trials = []
            for w, sl in zip(panel.worlds, panel.slices(), strict=True):
                rows = [dict(tick=int(t), agent=int(i), observation=x.tolist(), action=int(a), label=int(a))
                        for t,i,x,a in zip(*(arrays[k][sl] for k in ('tick','agent','x','action')), strict=True)]
                agrees = agreement(rows)
                trials.append(dict(**w, joint_survival=w['independent'] and w['parent_alive'] and w['pup_alive'],
                                   parental_recovery=parental_recovery(rows, w['parent_death_tick']),
                                   student_states=agrees, teacher_states=agrees, paired_actions=agrees,
                                   student_trace=rows, teacher_trace=rows))
        else:
            actor = recorder = LogitRecorder(policy) if neural else policy
            if mode == 'greedy':
                actor = Greedy(actor)
            trials = [trial(x, y, actor) for x,y in zip(panel.episodes(), reference.episodes(), strict=True)]
            visits = [r for t in trials for r in t['student_trace']]
            controls = [r for t in trials for r in t['teacher_trace']]
            arrays['offline_labels'] = np.array([r['label'] for r in visits], dtype=np.uint8)
            arrays['on_teacher'] = np.array([r['action'] for r in controls], dtype=np.uint8)
            if neural:
                z = torch.cat(recorder.batches)
                arrays['on_teacher_logits'] = z.numpy()
                record_predictions(visits, torch.from_numpy(arrays['logits']))
                record_predictions(controls, z)
    result = report(trials, original, complete)
    return pack(arrays, worlds=panel.worlds, report=result)


def evaluate_one(campaign, key, policy, mode, data, reference=None, source=None):
    plan, log = campaign.plan, campaign.log
    start = perf_counter()
    expert = key == EXPERT
    if key in log.index or (not expert and reference is None):
        raise ValueError('missing teacher or duplicate panel')
    panel = collect_panel(plan, 'diagnostic', policy, mode, logits=isinstance(policy, Policy))
    if expert:
        reference = panel
    else:
        panel.check(plan, 'diagnostic', reference)
    payload = score_panel(policy, mode, panel, reference, campaign.original.x, data.rows.x)
    counts = cost(panel, expert)
    if not expert:
        counts['expert_rows'] = len(panel.arrays['action'])
        counts['expert_forward_calls'] = len(panel.worlds)  # one offline batch per family in trial()
    if key == UNIFORM:
        counts['uniform_controlled'] = counts.pop('student_controlled')
    log.add(key, dict(mode=mode, controller=state_hash(policy), origin=source,
                      dataset=campaign.identity, aggregate=data.identity,
                      reference=None if expert else log.link(EXPERT),
                      seconds=perf_counter()-start, **counts), payload)


def diagnose(campaign):
    """The complete training matrix must exist before any scientific diagnostic panel."""
    campaign.ready()
    log, plan = campaign.log, campaign.plan
    if EXPERT not in log.index:
        evaluate_one(campaign, EXPERT, CareControl(TEACHER), 'sampled', campaign.base())
    reference = Panel.decode(log.read(EXPERT)).check(plan, 'diagnostic')
    if UNIFORM not in log.index:
        evaluate_one(campaign, UNIFORM, Uniform(), 'sampled', campaign.base(), reference)
    active, data = None, None
    for key, (arch, seed, method, interval, mode) in evaluation_keys(plan):
        if key in log.index:
            continue
        if active != (arch, seed, method):
            active, data = (arch, seed, method), campaign.base()
        while len(data.rounds) < plan.budget(method, interval)['rounds']:
            data = campaign.extend(arch, seed, method, len(data.rounds)+1, data)
        learner = campaign.read_checkpoint(arch, seed, method, interval, data)
        source = log.link(checkpoint_key(arch, seed, method, interval))
        evaluate_one(campaign, key, learner.policy, mode, data, reference, source)
    return dict(panels=2+sum(1 for _ in evaluation_keys(plan)), reference=log.link(EXPERT))


def result(log, key):
    return unpack(log.read(key))[1]['report']
