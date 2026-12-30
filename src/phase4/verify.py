"""Recount the exported rows independently of the analysis tensor layout."""
from collections import Counter, defaultdict
from math import fsum, isclose

from .plan import CONTROLLERS, NEURAL, SLOTS, indices, require


def independent_counts(rows, result):
    seen, panels, sums = set(), Counter(), Counter()
    pairs = defaultdict(dict)
    for r in rows:
        block, arm, name = r['panel'].split('/', 2)
        s, i = r['slot'], r['source_index']
        key = (name, arm, s, i)
        require(key not in seen and name in CONTROLLERS and 0 <= s < 64 and block == str(s//8)
                and arm in SLOTS[s].arms and i in indices(arm), 'duplicate or invalid export row')
        seen.add(key)
        panels[r['panel']] += 1
        j = int(r['independent'] and r['parent_alive'] and r['pup_alive'])
        require(j == r['joint'] and r['independent'] == r['pup_alive'] and
                r['elapsed']+r['absorbing'] == 100, 'inconsistent exported outcome')
        group = name.rsplit('/', 1)[0] if name in NEURAL else name
        sums[arm, group] += j
        if name in NEURAL:
            a, m, seed = NEURAL[name]
            h = {('original', 'A'): 'H1', ('deep', 'C1'): 'H2'}.get((a, arm))
            if h and m != 'fixed':
                pairs[h, seed, s, i][m] = j
    require(len(seen) == 240000 and len(panels) == 2400, 'wrong physical denominators')
    for arm in ('A','C1','C2','C3','C4'):
        for name, counts in result['risks'][arm].items():
            require(sums[arm, name] == counts['successes'], 'controller success count drift')
    for h, denominator in [('H1', 9216), ('H2', 3072)]:
        stats = result['primary'][h]
        changes = [v['dagger']-v['matched'] for k, v in pairs.items() if k[0] == h]
        require(len(changes) == stats['n'] == denominator and
                (changes.count(1), changes.count(-1)) == (stats['gain'], stats['loss']) and
                isclose(100*sum(changes)/denominator, stats['pp'], abs_tol=1e-10), 'primary recount failed')
    return dict(families=len(seen), panels=len(panels), primary_pairs=len(pairs))


def cell_coverage(rows):
    """Equal weight per defined model estimate. Expose the model and visit denominators."""
    grouped = defaultdict(dict)
    for r in rows:
        name = r['controller']
        if name not in NEURAL:
            continue
        a, m, i = NEURAL[name]
        k = '/'.join((a, m, r['arm'], r['trace'], r['subset']))
        require(i not in grouped[k], 'duplicate model in coverage')
        grouped[k][i] = r
    summary = {}
    for k, group in grouped.items():
        require(set(group) == set(range(8)), 'missing model in coverage')
        metrics = {}
        for field in group[0]['metrics']:
            defined = [r['metrics'][field] for r in group.values() if r['decisions']]
            metrics[field] = dict(n_models=len(defined),
                                  decision=fsum(v[0] for v in defined)/len(defined) if defined else None,
                                  identity=fsum(v[1] for v in defined)/len(defined) if defined else None)
        summary[k] = dict(decisions=sum(r['decisions'] for r in group.values()), metrics=metrics)
    return summary
