"""Bounded offline analysis of committed traces, with explicit denominators."""
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
import io
import gzip
import json
import shutil

import numpy as np

from .analysis import Outcomes, contrasts, coverage_changes, slots_for
from .campaign import manifest, read_panel, verify_copy
from .frozen import admitted, file_sha, original_keys
from .journal import LIMIT, database, external, open_shard, put_json
from .plan import ARMS, CONTROLLERS, NEURAL, SLOTS, indices, require, schedule
from .scoring import mechanisms, membership, scores


@contextmanager
def compressed(path):
    with path.open('xb') as f, gzip.GzipFile(fileobj=f, mode='wb', mtime=0, compresslevel=3) as gz:
        with io.TextIOWrapper(gz, encoding='utf8') as stream:
            yield stream


def ratio(a, b):
    return a/b if b else None


def accumulate(counter, r):
    counter['assigned'] += 1
    for k, v in r.items():
        if k not in ('fate','final_pair','parent','offspring') and isinstance(v, (int, float)):
            counter[k] += v
            counter[k+'_n'] += 1
    for field in ('first_feed', 'recovery_tick', 'parent_death_tick', 'pup_death_tick'):
        counter[field+'_observed'] += int(r[field] is not None)
    counter['final_pair_'+str(r['final_pair'])] += 1
    for role in ('parent', 'offspring'):
        for j, gain in enumerate(r['gain_parent' if role == 'parent' else 'gain_pup']):
            counter[f'{role}_gain_{j}'] += gain
        for k, v in r[role].items():
            if isinstance(v, list):
                for j, value in enumerate(v):
                    counter[f'{role}_{k}_{j}'] += value
            elif v is not None:
                counter[f'{role}_{k}'] += v
                counter[f'{role}_{k}_n'] += 1


def summary(c):
    require(c['assigned'] == c['never']+c['eligible']+c['censored']
            and c['joint'] == c['independent']-c['posthumous']-c['later_loss']
            and c['elapsed']+c['absorbing'] == c['assigned']*100, 'incomplete denominators')
    def feed(x, y):
        return ratio(100*c[x], c[y])
    return dict(counts=dict(c), attendance=ratio(c['attended'], c['care']),
                recovery=ratio(c['recovered'], c['eligible']), failed=c['eligible']-c['recovered'],
                later_loss_given_live=ratio(c['later_loss'], c['live_independence']),
                feeds_per_100=feed('parent_feeds','parent_ticks'),
                feeds_per_100_through60=feed('feeds_through60','ticks_through60'),
                feeds_per_100_later=feed('feeds_later','ticks_later'),
                errors_per_family=c['parent_errors']/c['assigned'])


def write_line(f, row):
    f.write(json.dumps(row, allow_nan=False, separators=(',', ':'))+'\n')


def panel_parts(p, raw, ref, offline, model, outcomes, stream, totals):
    novel = ~membership(raw['x'], model)
    records = list(mechanisms(raw, offline['label'], novel))
    outcomes.register(p, records)
    for (s, i), r in zip(p.pairs, records, strict=True):
        write_line(stream, dict(panel=p.key, slot=s, source_index=i, **r))
        accumulate(totals[(p.controller, p.arm)], r)
        if p.arm == 'A':
            for a in SLOTS[s].arms:
                if a.startswith('C') and i in indices(a):
                    accumulate(totals[(p.controller, a+'_A')], r)
    parts = []
    for x, label, action, logits in [
            (raw, offline['label'], raw['action'], raw.get('logits')),
            (ref, ref['action'], None, offline.get('common'))]:
        lengths = ((np.where(x['facts'][:, 0] > 0, x['facts'][:, 0], 100)).astype(int)
                   +41*(x['facts'][:, 1] == 0))
        parts.append(dict(x=x['x'], y=label, action=action, z=logits,
                          slot=np.repeat([s for s, _ in p.pairs], lengths),
                          index=np.repeat([i for _, i in p.pairs], lengths)))
    return parts


def trace_report(name, arm, chunks, original, model, pair, stream, values):
    """Slice each visitation stream before constructing any reference or complement."""
    def concatenate(j):
        return {k: np.concatenate([c[j][k] for c in chunks]) for k in chunks[0][j]
                if chunks[0][j][k] is not None}

    visits, reference = concatenate(0), concatenate(1)
    _coverage_view(name, arm, visits, reference, original, model, pair, stream, values)
    if arm == 'A':
        for shift in ('C1', 'C2', 'C3', 'C4'):
            _coverage_view(name, shift+'_A', _matched(visits, shift), _matched(reference, shift),
                           original, model, pair, stream, values)


def _matched(columns, shift):
    # The two trajectories share family keys but may have different decision counts.
    mask = (np.isin(columns['slot'], slots_for(shift)) &
            np.isin(columns['index'], indices(shift)))
    return {key: data[mask] for key, data in columns.items()}


def _coverage_view(name, arm, visits, reference, original, model, pair, stream, values):
    teacher = frozenset(row.tobytes() for row in reference['x'])
    for trace, columns in (('autonomous', visits), ('common', reference)):
        common = trace == 'common'
        if common and name not in NEURAL:
            continue
        x, y, z = columns['x'], columns['y'], columns.get('z')
        action = z.argmax(1) if common else columns['action']
        partitions = {'all': np.ones(len(y), bool)}
        refs = {'original': membership(x, original)}
        if name in NEURAL:
            refs['model'] = membership(x, model)
            values[(arm, name, trace)] = ratio(int(refs['model'].sum()), len(y))
        if not common:
            refs['evaluation_teacher'] = membership(x, teacher)
        elif pair is not None:
            m, d = (membership(x, v) for v in pair)
            partitions.update(both=m & d, dagger_only=d & ~m, matched_only=m & ~d,
                              neither=~m & ~d)
        for key, seen in refs.items():
            partitions[key+'_seen'] = seen
            partitions[key+'_unseen'] = ~seen
        for row in scores(x, action, y, z, partitions):
            write_line(stream, dict(controller=name, arm=arm, trace=trace, **row))


def probe_summary(probes):
    out = {}
    for name, panels in probes.items():
        out[name] = []
        for k in range(3):
            row = {}
            for group in panels[0][k]:
                count, tv, mismatch = (sum(x[k][group][j] for x in panels) for j in range(3))
                row[group] = dict(n=count, tv=ratio(tv,count), mismatch=ratio(mismatch,count))
            out[name].append(row)
    return out


def summarize(logs, doc, train, data, output):
    root = external(output)
    root.mkdir(mode=0o700)
    if shutil.disk_usage(root).free < LIMIT['temporary'] + LIMIT['reserve']:
        raise OSError(28, 'insufficient report space')
    original = original_keys(data)
    pools = {'teacher': original, 'uniform': original}
    for name in NEURAL:
        pools[name] = admitted(train, name, original)
    held = {name: train.meta(f'fit/{a}/{i}/{m}/40')['scores']['heldout']['all']['accuracy']
            for name, (a, m, i) in NEURAL.items()}
    outcomes = Outcomes()
    totals, probes, values = defaultdict(Counter), defaultdict(list), {}
    with compressed(root/'families.jsonl.gz') as families, \
            compressed(root/'coverage.jsonl.gz') as coverage:
        for name in CONTROLLERS:
            if shutil.disk_usage(root).free < LIMIT['reserve']+32*1024**2:
                raise OSError(28, 'report storage limit')
            pair = None
            if name in NEURAL:
                a, m, i = NEURAL[name]
                if m in ('matched', 'dagger'):
                    pair = [pools[f'{a}/{j}/{i}'] for j in ('matched', 'dagger')]
            for arm in ARMS:
                chunks = []
                for block, log in enumerate(logs):
                    for p in schedule(block):
                        if p.controller == name and p.arm == arm:
                            raw, ref, offline, info = read_panel(log, p)
                            if 'rotation' in info:
                                probes[name].append(info['rotation'])
                            chunks.append(panel_parts(p, raw, ref, offline, pools[name],
                                                      outcomes, families, totals))
                trace_report(name, arm, chunks, original, pools[name], pair, coverage, values)
    require(len(probes) == 49 and all(len(p) == 4 for p in probes.values()), 'missing rotation probes')
    result = contrasts(outcomes, doc['registry']['bases'], held)
    result['tiers'] = dict(primary=['H1', 'H2'],
                           secondary=['secondary', 'risks', 'rotation', 'prediction', 'input_rotation'],
                           exploratory=['identical_responses', 'coverage_association', 'mechanisms'])
    result['coverage_association'] = coverage_changes(values, result['secondary'])
    result['input_rotation'] = probe_summary(probes)
    from .figures import figures
    figures(root, result)
    put_json(root/'comparisons.json', result)
    put_json(root/'mechanisms.json', {f'{k}/{arm}': summary(v) for (k,arm),v in totals.items()})
    from .verify import independent_counts, cell_coverage
    with gzip.open(root/'families.jsonl.gz', 'rt') as stream:
        verified = independent_counts(map(json.loads, stream), result)
    with gzip.open(root/'coverage.jsonl.gz', 'rt') as stream:
        put_json(root/'coverage_cells.json', cell_coverage(map(json.loads, stream)))
    times = [meta for log in logs for k, (meta, _) in log.index.items() if k != 'manifest']
    put_json(root/'checks.json', dict(verified=verified, events=len(times),
                                     panel_wall_s=sum(h['seconds'] for h in times),
                                     panel_cpu_s=sum(h['cpu'] for h in times)))
    files = {p.name: file_sha(p) for p in root.iterdir()}
    put_json(root/'complete.json', dict(files=files, heads=[log.head for log in logs], plan=doc['plan']))
    return files


def analyze(root, doc, train, data, certificates, output):
    require(len(certificates) == 8, 'all eight backup receipts required')
    with ExitStack() as stack:
        logs = []
        for b, receipt in enumerate(certificates):
            head = verify_copy(root, doc, b, receipt)['head']
            logs.append(stack.enter_context(open_shard(database(root,b), manifest(doc,b), expected=head)))
        return summarize(logs, doc, train, data, output)


def incomplete(root, doc):
    """Worst/best bounds on raw joint outcomes. Never fit or test an incomplete panel."""
    from .campaign import reconcile, raw_key, energies
    from .rollout import validate_raw
    from .statistics import bounds

    result = {}
    for h, arch, arm in [('H1','original','A'), ('H2','deep','C1')]:
        partial = {}
        for block in range(8):
            path = database(root, block)
            if not path.exists():
                continue
            with open_shard(path, manifest(doc, block)) as log:
                reconcile(log, doc, schedule(block), complete=False)
                for p in schedule(block):
                    if p.arm != arm or p.controller not in NEURAL or raw_key(p) not in log.index:
                        continue
                    a, m, i = NEURAL[p.controller]
                    if a == arch and m in ('dagger','matched'):
                        raw = validate_raw(log.read(raw_key(p)), energies(p), True)
                        for pair, facts in zip(p.pairs, raw['facts'], strict=True):
                            partial[(m, i, pair)] = int(facts[3] and facts[4])
        total = 8*64*len(indices(arm))
        result[h] = dict(per_method=total, available=len(partial), missing=2*total-len(partial),
                         bounds_pp=bounds(partial, total))
    return dict(descriptive_only=True, **result)
