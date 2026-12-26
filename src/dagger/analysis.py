"""Prespecified exploratory diagnostic contrasts. Families are paired within geometry."""
from dataclasses import asdict
from itertools import product

import numpy as np

from .campaign import checkpoint_key
from .design import ARCHS, METHODS
from .diagnostics import EXPERT, result


def holm(pvalues):
    order = np.argsort(pvalues)
    adjusted = np.empty(len(order))
    ceiling = 0.
    for i, index in enumerate(order):
        ceiling = max(ceiling, (len(order)-i)*pvalues[index])
        adjusted[index] = min(1., ceiling)
    return adjusted.tolist()


def statistics(outcomes, initializations, geometries):
    """Inputs have axes architecture, method, initialization, geometry, condition."""
    y = np.asarray(outcomes)
    n, g = len(initializations), len(geometries)
    if (y.ndim != 5 or y.shape[:-1] != (2, 3, n, g) or not y.shape[-1] or min(n, g) < 2
            or not np.isin(y, (0, 1)).all() or len(set(initializations)) != n or len(set(geometries)) != g):
        raise ValueError('expected complete crossed binary outcomes')
    # Keep integer differences through sign flips so equality at the boundary is exact.
    totals = y.sum(axis=-1, dtype=np.int64)
    change = totals[:, 2] - totals[:, 1]
    contrast = np.stack((change[0], change[1], change[1]-change[0]))
    rng = np.random.default_rng(314159)
    ii = rng.integers(n, size=(10_000, n))
    gg = rng.integers(g, size=(10_000, g))
    signs = np.array(list(product((-1, 1), repeat=n)))
    scale = 100/y.shape[-1]
    primary = {}
    names = ('original_dagger_minus_matched', 'deep_dagger_minus_matched', 'interaction')
    for name, matrix in zip(names, contrast, strict=True):
        paired = matrix.mean(1)*scale
        conditional = paired[ii].mean(1)
        crossed = matrix[ii[:, :, None], gg[:, None, :]].mean((1, 2))*scale
        sums = matrix.sum(1)
        p = float((np.abs(signs @ sums) >= abs(sums.sum())).mean())
        primary[name] = dict(mean_pp=float(paired.mean()), median_pp=float(np.median(paired)),
                             paired_pp=paired.tolist(), sign_flip_p=p,
                             bootstrap_95_pp=np.percentile(conditional, [2.5,97.5]).tolist(),
                             crossed_95_pp=np.percentile(crossed, [2.5,97.5]).tolist(),
                             omit_geometry_pp=[float(np.delete(matrix, j, 1).mean()*scale) for j in range(g)])
    for row, p in zip(primary.values(), holm([r['sign_flip_p'] for r in primary.values()]), strict=True):
        row['holm_p'] = p
    cells = {f'{a}/{m}': dict(by_seed_joint=y[i,j].sum((1,2)).tolist(),
                              mean_percent=float(100*y[i,j].mean()),
                              by_seed_geometry_joint=totals[i,j].tolist())
             for i,a in enumerate(ARCHS) for j,m in enumerate(METHODS)}
    secondary = {}
    for i, arch in enumerate(ARCHS):
        for j in (1, 2):
            secondary[f'{arch}_{METHODS[j]}_minus_fixed'] = (
                (totals[i,j]-totals[i,0]).mean(1)*scale).tolist()
    for j, m in enumerate(METHODS):
        secondary[f'deep_minus_original_{m}'] = ((totals[1,j]-totals[0,j]).mean(1)*scale).tolist()
    return dict(panel='diagnostic', outcome='greedy_joint_survival_at_100', initializations=initializations,
                geometries=geometries, conditions_per_geometry=y.shape[-1], families_per_seed=g*y.shape[-1],
                bootstrap_resamples=10_000, bootstrap_seed=314159, cells=cells,
                contrasts=primary, secondary_paired_pp=secondary)


def analyze(log, plan):
    ref = result(log, EXPERT)['families']
    if [(w['world_seed'], w['condition']) for w in ref] != [
            (seed, asdict(c)) for seed, c in plan.panel('diagnostic')]:
        raise ValueError('wrong diagnostic reference')
    shape = (len(ARCHS), len(METHODS), len(plan.seeds), len(plan.diagnostic), len(plan.conditions))
    y = np.empty(shape, dtype=np.int8)
    for i, a in enumerate(ARCHS):
        for j, m in enumerate(METHODS):
            for k, seed in enumerate(plan.seeds):
                origin = checkpoint_key(a, seed, m, 40)
                key = f'diagnostic/{origin}/greedy'
                if log.meta(key)['origin'] != log.link(origin) or log.meta(key)['reference'] != log.link(EXPERT):
                    raise ValueError('wrong endpoint or reference panel')
                rows = result(log, key)['families']
                for w, control in zip(rows, ref, strict=True):
                    if any(w[f] != control[f] for f in ('world_seed','condition','initial_hash','orientation')):
                        raise ValueError('unpaired diagnostic family')
                    if type(w['joint_survival']) is not bool:
                        raise ValueError('missing family outcome')
                y[i,j,k] = np.array([w['joint_survival'] for w in rows]).reshape(shape[-2:])
    report = statistics(y, plan.seeds, plan.diagnostic)
    bearings = np.array([w['orientation'] for w in ref]).reshape(shape[-2:])
    if not np.all(bearings == bearings[:, :1]):
        raise ValueError('feeder direction changed within geometry')
    groups = {}
    for orientation in ('north', 'south', 'east', 'west', 'non_east'):
        selected = bearings != 'east' if orientation == 'non_east' else bearings == orientation
        counts = {f'{a}/{m}': y[i,j][:, selected].sum(1).tolist()
                  for i,a in enumerate(ARCHS) for j,m in enumerate(METHODS)}
        groups[orientation] = dict(families_per_seed=int(selected.sum()),
                                   geometries=int(selected[:, 0].sum()),
                                   joint_by_seed=counts if selected.any() else None)
    report['orientation'] = groups
    return report
