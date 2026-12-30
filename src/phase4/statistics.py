"""Paired finite-panel estimates. Only H1 and H2 enter Holm's family."""
from itertools import product
import numpy as np

from .plan import DIRECTIONS, SLOTS, require


def sign_tail(deltas):
    # Integer numerator per ID. A common denominator cancels in every sign comparison.
    d = np.asarray(deltas)
    require(d.shape == (8,) and np.issubdtype(d.dtype, np.signedinteger), 'eight signed counts required')
    v = list(map(int, d))
    extreme = sum(abs(sum(x*y for x, y in zip(v, s))) >= abs(sum(v))
                  for s in product((-1, 1), repeat=8))
    return dict(extreme=extreme, sign_vectors=256, p=extreme/256)


def holm(p):
    require(len(p) == 2 and all(0 <= x <= 1 for x in p), 'two valid primary p-values required')
    a, b = sorted(range(2), key=p.__getitem__)
    adjusted = [0., 0.]
    adjusted[a] = min(1., 2*p[a])
    adjusted[b] = max(adjusted[a], float(p[b]))
    return adjusted


def bounds(known, assigned):
    """Worst and best signed paired percentages allowing every missing bit."""
    lo, hi = [], []
    for m in ('dagger', 'matched'):
        vals = [v for (method, _, _), v in known.items() if method == m]
        require(len(vals) <= assigned and all(v in (0, 1) for v in vals), 'bad observed outcomes')
        lo.append(sum(vals))
        hi.append(sum(vals)+assigned-len(vals))
    return [100*(lo[0]-hi[1])/assigned, 100*(hi[0]-lo[1])/assigned]


def interval(v):
    return np.percentile(v, [2.5, 97.5]).tolist()


class Draws:
    """Reusable resampling counts. Slot s pairs with s+32 in the same stratum."""
    def __init__(self, draws=20_000):
        rng = np.random.Generator(np.random.PCG64(417031))
        ids = rng.integers(8, size=(draws, 8))
        self.seeds = np.stack([(ids == j).mean(1) for j in range(8)], axis=1)
        copies = rng.integers(2, size=(draws, 32, 2)).sum(2)
        self.bases = np.column_stack((2-copies, copies))
        # Rotation groups have only one observation per full stratum. Coarsen by
        # native bearing and draw whole groups, including all four views together.
        self.groups = np.zeros((draws, 32))
        for d in DIRECTIONS:
            ix = [s.number for s in SLOTS[:32] if s.bearing == d]
            sampled = rng.choice(ix, size=(draws, len(ix)))
            for j in ix:
                self.groups[:, j] = (sampled == j).sum(1)

    def estimate(self, matrix, slots, *, rotation=False):
        # matrix is a paired effect in PP after averaging conditions per base
        require(matrix.shape == (8, len(slots)) and np.isfinite(matrix).all(), 'invalid paired matrix')
        if rotation:
            require(list(slots) == list(range(32)), 'incomplete rotation groups')
            weights = self.groups/32
        else:
            require(len(slots) == len(set(slots)) and set(slots) <= set(range(64))
                    and all((s+32) % 64 in slots for s in slots), 'unpaired design stratum')
            weights = self.bases[:, slots]/len(slots)
        by_id, by_base = matrix.mean(1), matrix.mean(0)
        result = dict(pp=float(matrix.mean()), median_pp=float(np.median(by_id)),
                      range_pp=[float(by_id.min()), float(by_id.max())], by_id_pp=by_id.tolist(),
                      id95=interval(self.seeds @ by_id), base95=interval(weights @ by_base),
                      crossed95=interval(((self.seeds @ matrix)*weights).sum(1)))
        if not rotation:
            pairs = {s: v for s, v in zip(slots, by_base)}
            diff = [v-pairs[s+32] for s, v in pairs.items() if s < 32]
            result['stratified_se_pp'] = float(np.linalg.norm(diff)/len(slots))
        return result


def sensitivity(matrix, slots, bases):
    def means(groups):
        return {str(g): float(matrix[:, [i for i, v in enumerate(groups) if v == g]].mean())
                for g in sorted(set(groups))}
    ids = matrix.mean(1)
    g = matrix.mean(0)
    bearings = np.array([SLOTS[s].bearing for s in slots])
    pattern = means([bases[s]['relative'] for s in slots])
    return dict(omit_id=((ids.sum()-ids)/7).tolist(), omit_base=((g.sum()-g)/(len(g)-1)).tolist(),
                omit_bearing={d: float(g[bearings != d].mean()) for d in DIRECTIONS},
                by_bearing=means(bearings), by_anchor=means([SLOTS[s].anchor for s in slots]),
                by_structure=means([SLOTS[s].stratum[1:] for s in slots]),
                relative_classes=len(pattern), equal_relative_pp=float(np.mean(list(pattern.values()))))


def compare(left, right, slots, draws, bases, *, primary=False):
    """Each fate-coded array is [initialization, base, native condition]."""
    require(left.shape == right.shape and left.ndim == 3 and left.shape[:2] == (8, len(slots))
            and np.isin(left, range(4)).all() and np.isin(right, range(4)).all(), 'missing fates')
    delta = (left == 3).astype(int) - (right == 3)
    mat = 100*delta.mean(2)
    result = draws.estimate(mat, slots)
    table = np.bincount((4*right+left).ravel(), minlength=16).reshape(4, 4)
    result.update(n=left.size, left=int((left == 3).sum()), right=int((right == 3).sum()),
                  gain=int((delta == 1).sum()), loss=int((delta == -1).sum()),
                  tied=int((delta == 0).sum()), right_to_left=table.tolist(),
                  independence_gain=int(table[0, 1:].sum()), independence_loss=int(table[1:, 0].sum()))
    if primary:
        result.update(sign_tail(delta.sum((1, 2))), sensitivity=sensitivity(mat, slots, bases))
    return result, mat


def concordance(x, y):
    x, y = np.asarray(x), np.asarray(y)
    v = x*y
    return dict(same=int((v > 0).sum()), opposite=int((v < 0).sum()), ties=int((v == 0).sum()),
                x=x.tolist(), y=y.tolist())


def spearman(x, y):
    def ranks(z):
        return ((z[:, None] > z).sum(1) + .5*(z[:, None] == z).sum(1))
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(np.corrcoef(ranks(x), ranks(y))[0, 1])


def rank_check(x, y):
    r = [spearman(np.delete(x, i), np.delete(y, i)) for i in range(8)]
    return dict(rho=spearman(x, y), omit_id=r)


def predictive(x, y):
    """Six cells by eight IDs. No model fitting or selection on held-out folds."""
    require(x.shape == y.shape == (6, 8) and np.isfinite(x).all() and np.isfinite(y).all(),
            'incomplete predictor table')
    folds = []
    for i in range(8):
        xt, yt = np.delete(x, i, 1), np.delete(y, i, 1)
        xm, ym = xt.mean(1), yt.mean(1)
        u, v = xt-xm[:, None], yt-ym[:, None]
        denom = float((u*u).sum())
        constant = not np.any(np.ptp(xt, axis=1))
        slope = 0. if constant else float((u*v).sum()/denom)
        base = abs(ym-y[:, i])
        err = abs(ym+slope*(x[:, i]-xm)-y[:, i])
        folds.append(dict(id=i, slope=slope, constant=constant, baseline=base.tolist(),
                          with_accuracy=err.tolist(), change=(err-base).tolist()))
    changes = np.array([f['change'] for f in folds])
    return dict(heldout=x.tolist(), joint=y.tolist(), folds=folds,
                by_cell=[rank_check(a, b) for a, b in zip(x, y)],
                mean_error_change=changes.mean(0).tolist(), overall=float(changes.mean()),
                paired=[concordance(x[i+2]-x[i+1], y[i+2]-y[i+1]) for i in (0, 3)])
