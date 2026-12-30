"""Paired analysis of completed assignments. No model or simulator access here."""
from collections import defaultdict
import numpy as np

from .plan import ARMS, ARCHS, CELLS, CONTROLLERS, DIRECTIONS, SLOTS, indices, require
from .statistics import Draws, compare, concordance, holm, predictive, rank_check


def slots_for(arm):
    return [s.number for s in SLOTS if arm in s.arms]


class Outcomes:
    def __init__(self):
        self.data = {arm: np.full((50, 64, 18), -1, np.int8) for arm in ARMS}

    def register(self, panel, records):
        records = list(records)
        require(len(records) == len(panel.pairs), 'wrong panel size')
        rows = self.data[panel.arm][CONTROLLERS.index(panel.controller)]
        for (s, i), r in zip(panel.pairs, records):
            require(panel.arm in SLOTS[s].arms and rows[s, i] == -1 and r['fate'] in range(4)
                    and (r['fate'] == 3) == bool(r['joint']), 'duplicate or inconsistent assignment')
            rows[s, i] = r['fate']

    def subset(self, arm, *, reference=False):
        a = self.data['A' if reference else arm][:, slots_for(arm)][:, :, indices(arm)]
        require(np.isin(a, range(4)).all(), 'incomplete outcomes')
        return a

    def audit(self):
        for a in ARMS:
            require(self.subset(a).size == (self.data[a] >= 0).sum(), 'extra families')
        require(sum(int((v >= 0).sum()) for v in self.data.values()) == 240000,
                'incomplete schedule')


def rotations(outcomes, draws):
    # Assemble all four orientations per anchor before any resampling.
    views = np.stack([outcomes.data[a][:, :32] == 3 for a in ('A', 'B1', 'B2', 'B3')])
    cardinal = np.empty_like(views)
    for j, slot in enumerate(SLOTS[:32]):
        cardinal[:, :, j] = np.roll(views[:, :, j], DIRECTIONS.index(slot.bearing), axis=0)
    risk = 100*cardinal.mean(3)
    east = risk[1]-risk[[0, 2, 3]].mean(0)
    span = np.ptp(risk, axis=0)
    summary = {}
    for i, name in enumerate(CONTROLLERS):
        summary[name] = dict(n_groups=32, by_bearing_pp=dict(zip(DIRECTIONS, risk[:, i].mean(1).tolist())),
                             east_minus_others_pp=east[i].tolist(), range_pp=span[i].tolist(),
                             net_of_teacher_pp=(east[i]-east[0]).tolist(),
                             by_spread_east_pp=[float(east[i, j:j+16].mean()) for j in (0, 16)])
    for i, (a, m) in enumerate(CELLS):
        j = slice(2+8*i, 10+8*i)
        summary[f'{a}/{m}'] = {label: draws.estimate(mat, list(range(32)), rotation=True)
                                for label, mat in [('east', east[j]), ('range', span[j]),
                                                   ('net_of_teacher', east[j]-east[0])]}
    return summary


def risks(a):
    result = {}
    for name, group in [('teacher', a[:1]), ('uniform', a[1:2])] + [
            (f'{x}/{y}', a[2+8*i:10+8*i]) for i, (x, y) in enumerate(CELLS)]:
        value = float((group == 3).mean())
        result[name] = dict(n=group.size, successes=int((group == 3).sum()), risk=value,
                            saturated=value <= .05 or value >= .95)
    return result


def contrasts(outcomes, bases, heldout, draws=None):
    outcomes.audit()
    draws = draws or Draws()
    primary, secondary, rates = {}, {}, {}
    pairs = [(f'{a}_{m}_minus_{v}', i+j, i+k)
             for i, a in ((0, 'original'), (3, 'deep'))
             for m, v, j, k in [('dagger','matched',2,1), ('matched','fixed',1,0),
                                ('dagger','fixed',2,0)]]
    pairs += [('deep_minus_original_'+m, j+3, j) for j, (_, m) in enumerate(CELLS[:3])]
    keep = {('A', 'original_dagger_minus_matched'): 'H1',
            ('C1', 'deep_dagger_minus_matched'): 'H2'}
    for arm in ('A', 'C1', 'C2', 'C3', 'C4'):
        slots = slots_for(arm)
        deltas = {}
        for reference in ([False, True] if arm != 'A' else [False]):
            label = arm+'_A' if reference else arm
            all_rows = outcomes.subset(arm, reference=reference)
            rates[label] = risks(all_rows)
            cells = all_rows[2:].reshape(6, 8, len(slots), -1)
            deltas[label] = {}
            for k, left, right in pairs:
                hypothesis = keep.get((label, k))
                stats, mat = compare(cells[left], cells[right], slots, draws, bases,
                                     primary=bool(hypothesis))
                deltas[label][k] = mat
                if hypothesis:
                    primary[hypothesis] = dict(arm=arm, contrast=k, **stats)
                else:
                    secondary[label+'/'+k] = stats
            interaction = deltas[label]['deep_dagger_minus_matched']-deltas[label]['original_dagger_minus_matched']
            secondary[label+'/interaction'] = draws.estimate(interaction, slots)
            if not reference:
                shifted = cells
            else:
                for (a, m), l, r in zip(CELLS, shifted, cells, strict=True):
                    secondary[arm+'/change/'+a+'/'+m] = compare(l, r, slots, draws, bases)[0]
                for k in deltas[arm]:
                    change = deltas[arm][k]-deltas[label][k]
                    secondary[arm+'/gap_change/'+k] = draws.estimate(change, slots)
    for k, p in zip(('H1', 'H2'), holm([primary[h]['p'] for h in ('H1', 'H2')])):
        primary[k].update(holm=p, reject=p <= .05)
    y = (outcomes.subset('A')[2:] == 3).reshape(6, 8, -1).mean(2)
    x = np.asarray([heldout[c] for c in CONTROLLERS[2:]]).reshape(6, 8)
    # Repeated outcomes are an audit, never an admission filter.
    patterns = (outcomes.subset('A')[2:] == 3).transpose(1, 0, 2).reshape(64, -1)
    groups = defaultdict(list)
    for i, row in enumerate(patterns):
        groups[row.tobytes()].append(i)
    return dict(primary=primary, secondary=secondary, risks=rates, rotation=rotations(outcomes, draws),
                prediction=predictive(x, y), identical_responses=[v for v in groups.values() if len(v)>1])


def coverage_changes(values, secondary):
    result = {}
    for arm in ('C1', 'C2', 'C3', 'C4'):
        for arch in ARCHS:
            y = np.array(secondary[arm+'/gap_change/'+arch+'_dagger_minus_matched']['by_id_pp'])
            for trace in ('common', 'autonomous'):
                def gap(view, i):
                    return (values[(view, f'{arch}/dagger/{i}', trace)]
                            - values[(view, f'{arch}/matched/{i}', trace)])
                x = np.array([100*(gap(arm, i)-gap(arm+'_A', i)) for i in range(8)])
                result[f'{arm}/{arch}/{trace}'] = dict(**concordance(x, y), **rank_check(x,y))
    return result
