"""Autonomous collection and separate, offline admission of training targets."""
from dataclasses import asdict, dataclass
import json
from types import SimpleNamespace

import numpy as np
import torch

from bc.artifacts import digest, frozen
from bc.audit import geometry
from bc.data import TEACHER, observations, rollout
from bc.evaluation import Greedy, LogitRecorder
from bc.metrics import overlap
from v2.care_task import CareControl, CareTask
from v2.models import Policy

from .design import QUOTA, Rows
from .storage import pack, unpack


@dataclass
class Panel:
    worlds: list
    arrays: dict

    def encode(self):
        return pack(self.arrays, worlds=self.worlds)

    @classmethod
    def decode(cls, payload):
        arrays, info = unpack(payload)
        return cls(info['worlds'], arrays)

    def slices(self):
        start = 0
        for w in self.worlds:
            stop = start + w['adult_decisions']
            yield slice(start, stop)
            start = stop

    def check(self, plan, r, paired=None):
        expected = plan.panel(r)
        a = self.arrays
        n = sum(w['adult_decisions'] for w in self.worlds)
        if (len(self.worlds) != len(expected) or a['x'].shape != (n, 12)
                or a['x'].dtype != np.float32 or not np.isfinite(a['x']).all()
                or any(a[k].dtype != np.uint8 or a[k].shape != (n,) for k in ('agent','tick','action'))
                or (a['action'] >= 6).any() or (a['agent'] > 1).any()):
            raise ValueError('incomplete or invalid panel')
        if 'logits' in a and (a['logits'].shape != (n, 6) or a['logits'].dtype != np.float32
                              or not np.isfinite(a['logits']).all()):
            raise ValueError('invalid logits')
        for i, ((seed, c), w, sl) in enumerate(zip(expected, self.worlds, self.slices(), strict=True)):
            if (w['world_seed'] != seed or w['action_seed'] != seed or w['condition'] != asdict(c)
                    or w['initial_conditions']['condition'] != asdict(c)
                    or w['outcome_followup_ticks'] != 100 or w['elapsed_ticks'] + w['absorbing_ticks'] != 100):
                raise ValueError('wrong seed, condition or follow-up')
            if paired is not None and any(digest(w[k]) != digest(paired.worlds[i][k]) for k in (
                    'initial_hash', 'initial_conditions', 'world_seed', 'action_seed')):
                raise ValueError('initial families differ')
            agent, tick = a['agent'][sl], a['tick'][sl]
            if np.any(np.diff(2*tick.astype(int)+agent) <= 0):
                raise ValueError('decisions out of order')
            for role, first, last in [(0, 0, w['parent_death_tick']), (1, 59, w['pup_death_tick'])]:
                if not np.array_equal(tick[agent == role], np.arange(first, last or 100)):
                    raise ValueError('invalid actor clock')
        return self

    def episodes(self):
        """Small adapter to replay the frozen Phase 2 per-tick inference interface."""
        a = self.arrays
        for w, sl in zip(self.worlds, self.slices(), strict=True):
            transitions = [SimpleNamespace(tick=int(t), agent=int(i), action=int(u), observation=x.tolist())
                           for t, i, u, x in zip(a['tick'][sl], a['agent'][sl], a['action'][sl],
                                                 a['x'][sl], strict=True)]
            # The frozen trial function compares live and decoded coordinates directly.
            initial = json.loads(json.dumps(w['initial_conditions']))
            metrics = dict(w, initial_conditions=initial)
            ids = {k: metrics.pop(k) for k in ('world_seed', 'initial_hash', 'action_seed')}
            yield SimpleNamespace(transitions=transitions, metrics=metrics, **ids)


def collect_panel(plan, r, policy, mode, *, logits=False):
    """This function gets no targets, reference trajectories or demonstration data."""
    worlds = plan.panel(r)
    if mode not in ('greedy', 'sampled') or (r != 'diagnostic' and not (
            (isinstance(policy, Policy) and mode == 'greedy') or
            (isinstance(policy, CareControl) and policy.behavior == TEACHER and mode == 'sampled'))):
        raise ValueError('unexpected rollout controller')
    task, records, parts = CareTask(), [], []
    with frozen(policy):
        actor = recorder = LogitRecorder(policy) if logits else policy
        if mode == 'greedy':
            actor = Greedy(actor)
        for seed, condition in worlds:
            ep = rollout(task, actor, seed, condition)
            records.append(dict(world_seed=ep.world_seed, action_seed=ep.action_seed,
                                initial_hash=ep.initial_hash, **ep.metrics))
            parts.extend(ep.transitions)
    a = {k: np.fromiter((getattr(t, k) for t in parts), dtype=np.uint8)
         for k in ('action', 'agent', 'tick')}
    a['x'] = observations(parts).numpy()
    if logits:
        a['logits'] = torch.cat(recorder.batches).numpy()
    return Panel(records, a).check(plan, r)


def positions(length, offset):
    if length < QUOTA:
        raise ValueError('short trajectory: retain the panel and halt without replacement')
    if not 0 <= offset < 1:
        raise ValueError('offset outside [0, 1)')
    # Exact integer arithmetic also handles the largest binary64 below one.
    numerator, denominator = float(offset).as_integer_ratio()
    return np.array([((j*denominator+numerator)*length)//(QUOTA*denominator)
                     for j in range(QUOTA)], dtype=np.uint32)


def selection(plan, r, panel):
    plan.block(r)  # In particular, reject the diagnostic panel before any label query.
    panel.check(plan, r)
    return np.concatenate([positions(sl.stop-sl.start, u) + sl.start
                           for sl, u in zip(panel.slices(), plan.offsets(r), strict=True)])


def admit(plan, r, panel, method):
    """Called only after the complete frozen rollout is durably stored."""
    if method not in ('matched', 'dagger'):
        raise ValueError('fixed BC has no additions')
    idx = selection(plan, r, panel)
    if method == 'matched':
        y = panel.arrays['action'][idx].copy()
    else:
        x = torch.from_numpy(panel.arrays['x'][idx])
        with torch.no_grad():
            y = CareControl(TEACHER).eval()(x).argmax(1).numpy().astype(np.uint8)
    return dict(index=idx, label=y)


def selected_rows(plan, r, panel, method, admitted):
    idx, y = admitted['index'], admitted['label']
    if (idx.dtype != np.uint32 or not np.array_equal(idx, selection(plan, r, panel))
            or y.dtype != np.uint8 or y.shape != (plan.increment,)
            or method not in ('dagger', 'matched')
            or (method == 'matched' and not np.array_equal(y, panel.arrays['action'][idx]))):
        raise ValueError('unverified sample or label origin')
    return Rows(torch.from_numpy(panel.arrays['x'][idx]), torch.from_numpy(y).long())


def composition(panel, idx):
    a = panel.arrays
    def describe(which):
        actor, ticks = a['agent'][which], a['tick'][which]
        return dict(n=len(ticks), roles=np.bincount(actor, minlength=2).tolist(),
                    tick_deciles=np.bincount(ticks//10, minlength=10).tolist(),
                    by_role_and_tick=[np.bincount(ticks[actor == i], minlength=100).tolist()
                                      for i in (0, 1)])
    return dict(eligible=describe(slice(None)), admitted=describe(idx),
                orientations=[geometry(w)['direction'] for w in panel.worlds])


def novelty(previous, rows, panel, admitted):
    seen, counts = overlap(previous.x, rows.x)
    ix = admitted['index']
    roles = torch.from_numpy(panel.arrays['agent'][ix]).long()
    acts = torch.from_numpy(panel.arrays['action'][ix]).long()
    distinct = len(set(map(bytes, rows.x.numpy())))
    return dict(**counts, repeated_rows=len(rows.y)-distinct,
                new_by_role=torch.bincount(roles[~seen], minlength=2).tolist(),
                new_by_action=torch.bincount(rows.y[~seen], minlength=6).tolist(),
                executed_matches=int((acts == rows.y).sum()),
                new_executed_matches=int(((acts == rows.y) & ~seen).sum()))
