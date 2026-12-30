"""Offline scores only. Read committed trajectories and keep genuine float32 identities."""
from itertools import groupby
import numpy as np
import torch

from bc.artifacts import frozen
from bc.data import TEACHER
from bc.evaluation import parental_recovery
from dagger.storage import pack, unpack
from v2.care_task import CareControl
from .plan import require
from .rollout import slices, P_FEED, Q_FEED, ATTENDED

# Map original action index to the corresponding clockwise action.
CW = np.array([0, 3, 4, 2, 1, 5])


def rotate_x(x, k):
    y = x.clone()
    for _ in range(k):
        for a in (0, 6, 9):
            y[:, a:a+2] = torch.stack((-y[:, a+1], y[:, a]), dim=1)
    return y


def probes(actor, x):
    """Counterfactual input rotation only. These vectors never enter training support."""
    with torch.no_grad():
        z = actor(x).double()
        p = z.softmax(1)
        mapping = np.arange(6)
        result = []
        for k in (1, 2, 3):
            mapping = CW[mapping]
            r = actor(rotate_x(x, k)).double()
            require(torch.isfinite(z).all() and torch.isfinite(r).all(), 'bad probe logits')
            tv = (p-r.softmax(1)[:, mapping]).abs().sum(1)/2
            disagree = r.argmax(1) != torch.from_numpy(mapping)[z.argmax(1)]
            tied = ((z == z.amax(1, keepdim=True)).sum(1) > 1) | (
                    (r == r.amax(1, keepdim=True)).sum(1) > 1)
            groups = dict(all=torch.ones(len(x), dtype=torch.bool), ties=tied, invisible=x[:, 2] <= 0,
                          low=x[:, 3] < .15, direction_tie=(x[:, 0].abs() == x[:, 1].abs())
                          & (x[:, 0] != 0))
            result.append({name: [int(mask.sum()), float(tv[mask].sum()), int(disagree[mask].sum())]
                           for name, mask in groups.items()})
        return result


def labels(x):
    # The teacher is a deterministic function of one row. Deduplicate within
    # this offline query, preserving signs of zero and every row's multiplicity.
    _, idx, inverse = np.unique(x.view('V48').reshape(-1), return_index=True, return_inverse=True)
    return CareControl(TEACHER)(torch.from_numpy(x[idx])).argmax(1).numpy()[inverse].astype('u1')


def score(raw, ref, endpoint, *, neural, anchor):
    result = dict(label=labels(raw['x']))
    detail = {}
    with frozen(endpoint.actor) as identity:
        require(identity == endpoint.weights, 'controller changed before scoring')
        if neural:
            # Match the archived per-tick batch shapes, including the maturation step.
            x = torch.from_numpy(ref['x'])
            boundaries = np.flatnonzero(np.diff(ref['tick'].astype(int))) + 1
            # A new family always starts at tick zero, even if the last actor died early.
            starts = np.r_[0, boundaries, len(x)]
            result['common'] = torch.cat([endpoint.actor(x[l:r])
                                          for l, r in zip(starts[:-1], starts[1:])]).numpy()
        if anchor and endpoint.receipt != 'uniform':
            detail['rotation'] = probes(endpoint.actor, torch.from_numpy(ref['x']))
    return pack(result, **detail)


def check_score(body, raw, ref, neural, teacher):
    a, m = unpack(body)
    require(set(a) == ({'label', 'common'} if neural else {'label'}) and
            a['label'].shape == raw['action'].shape and a['label'].dtype == np.uint8
            and (a['label'] < 6).all(), 'invalid offline labels')
    if teacher:
        require(np.array_equal(a['label'], raw['action']), 'teacher label integrity')
    if neural:
        z = a['common']
        require(z.dtype == np.float32 and z.shape == (len(ref['x']), 6)
                and np.isfinite(z).all(), 'unaligned expert trace')
    return a, m


def first(mask):
    return int(np.argmax(mask)) if mask.any() else None


def longest(bits):
    return max((sum(1 for _ in g) for key, g in groupby(bits) if key), default=0)


def role_errors(ticks, mistakes, novel):
    def at(flag):
        return int(ticks[np.argmax(flag)]) if flag.any() else None
    out = dict(first_error=at(mistakes), first_unseen=at(novel),
               longest_error=longest(mistakes), decisions=len(ticks),
               errors=int(mistakes.sum()), unseen=int(novel.sum()))
    for t in (20, 40, 60, 80, 100):
        out[f'through_{t}'] = [int((ticks < t).sum()), int(mistakes[ticks < t].sum()),
                               int(novel[ticks < t].sum()), int((ticks == t-1).any())]
    for label, window in [('dependent', ticks < 59), ('maturation', ticks == 59), ('later', ticks >= 60)]:
        out[label] = [int(window.sum()), int(mistakes[window].sum()), int(novel[window].sum())]
    return out


def mechanisms(raw, targets, novel):
    """One record per assigned family. Death and survival are in completed ticks."""
    for i, sl in enumerate(slices(raw)):
        p, q, elapsed, pup, parent = raw['facts'][i].tolist()
        mask = raw['events'][i]
        attended = (mask[:q or 59] & ATTENDED) != 0
        debt = peak = 0
        for a in attended:
            debt = max(0, debt + (-1 if a else 1))
            peak = max(peak, debt)
        at60 = int(not p or p > 60)
        ptime = p or 100
        feed = (mask[:ptime] & P_FEED) != 0
        errors = raw['action'][sl] != targets[sl]
        ticks, agent = raw['tick'][sl], raw['agent'][sl]
        rec = parental_recovery([dict(agent=0, tick=int(t), label=0, action=int(e))
                                 for t, e in zip(ticks[agent == 0], errors[agent == 0])], p or None)
        roles = [role_errors(ticks[agent == j], errors[agent == j], novel[sl][agent == j])
                 for j in (0, 1)]
        if 'logits' in raw:
            for j, role in enumerate(roles):
                ix = first((agent == j) & errors)
                if ix is not None:
                    z = raw['logits'][sl][ix].astype(float)
                    prob = np.exp(z-z.max())
                    prob /= prob.sum()
                    role['first_error_teacher_probability'] = float(prob[targets[sl][ix]])
                    role['first_error_margin'] = float(np.diff(np.sort(z)[-2:])[0])
        joint = int(pup and parent)
        # Fate indices match the Phase 4 proposal's transition table.
        fate = 0 if not pup else 1 if not at60 else 2 if not parent else 3
        yield dict(joint=joint, independent=pup, parent_alive=parent, pup_alive=pup,
                   fate=fate, final_pair=2*parent+pup, parent60=at60, live_independence=pup*at60,
                   posthumous=int(fate == 1), later_loss=int(fate == 2),
                   parent_death_tick=p or None, pup_death_tick=q or None,
                   starvation=int(bool(p)), neglect=int(bool(q)), care=len(attended),
                   attended=int(attended.sum()), longest_absence=longest(~attended), peak_debt=peak,
                   parent_ticks=ptime, pup_ticks=q or 100, elapsed=elapsed, absorbing=100-elapsed,
                   first_feed=first(feed), longest_without_food=longest(~feed),
                   parent_feeds=int(feed.sum()), pup_feeds=int(np.count_nonzero(mask & Q_FEED)),
                   feeds_through60=int(feed[:60].sum()), feeds_later=int(feed[60:].sum()),
                   ticks_through60=min(60, ptime), ticks_later=max(0, ptime-60),
                   gain_parent=raw['gains'][i, 0].tolist(), gain_pup=raw['gains'][i, 1].tolist(),
                   eligible=int(rec['eligible']), recovered=int(rec['recovered'] is True),
                   censored=int(rec['horizon_censored']), never=int(rec['first_disagreement_tick'] is None),
                   recovery_tick=rec['recovery_tick'], parent=roles[0], offspring=roles[1])


def membership(x, pool):
    return np.fromiter((row.tobytes() in pool for row in x), dtype=bool, count=len(x))


def scores(x, action, target, logits, partitions):
    """Compute both weightings over the entire controller-arm, not panel means."""
    sample = np.arange(len(x))
    both = (target >= 1) & (target <= 4)
    values = dict(executed=action == target)
    if logits is not None:
        z = torch.from_numpy(logits).double()
        logp = z.log_softmax(1)
        top = z.topk(2, dim=1).values
        values.update(argmax=z.argmax(1).numpy() == target,
                      probability=logp.numpy()[sample, target],
                      entropy=(-(logp.exp()*logp).sum(1)).numpy(),
                      margin=(top[:, 0]-top[:, 1]).numpy())
        values['probability'] = np.exp(values['probability'])
    for name, mask in partitions.items():
        ix = sample[mask]
        ids = x[ix].view('V48').reshape(-1)
        unique, inv, counts = np.unique(ids, return_inverse=True, return_counts=True)
        metrics = {}
        for k, v in values.items():
            y = v[ix].astype(float)
            metrics[k] = [float(y.mean()), float((np.bincount(inv, weights=y)/counts).mean())] if len(ix) else [None, None]
        moves = ix[both[ix]]
        yield dict(subset=name, decisions=len(ix), unique=len(unique),
                   teacher_moves=len(moves), direction_errors=int((action[moves] != target[moves]).sum()),
                   metrics=metrics)
