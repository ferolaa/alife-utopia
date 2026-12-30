"""Bounded engineering workload. Uses only dedicated fixture IDs and synthetic weights."""
from pathlib import Path
import json
import resource
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))

import torch

from phase4.frozen import endpoint, Endpoint
from phase4.journal import append, backup, capacity, database, open_shard, restore
from phase4.layouts import native
from phase4.plan import FIXTURES, indices
from phase4.rollout import raw_panel, validate_raw
from phase4.scoring import score, check_score
from v2.evaluation import state_hash
from v2.models import Policy


def synthetic(name):
    if name in ('uniform', 'teacher'):
        return endpoint(None, name)
    model = Policy(name, 181).eval().requires_grad_(False)
    return Endpoint(model, 'synthetic', state_hash(model), 'synthetic', None)


def project(rows):
    """Size using historical exposure and a second stress scenario, not a performance forecast."""
    # Mean decisions per assigned family from the frozen 40/greedy panel cost table.
    visits = dict(original=103.16464120370371, deep=115.8828125,
                  teacher=118.15277777777777, uniform=70.35416666666667)
    ref = {r['arm']: r['decisions'] for r in rows if r['actor'] == 'teacher'}
    neural = [r for r in rows if r['actor'] in ('original','deep')]
    estimates = {}
    for key in ('size','elapsed','cpu'):
        cost = sum(r[key] for r in neural)/sum(r['decisions']+ref[r['arm']] for r in neural)
        total = 4800*24*(visits['original']+visits['deep']+2*visits['teacher'])*cost
        for name in ('teacher','uniform'):
            controls = [r for r in rows if r['actor'] == name]
            total += 4800*visits[name]*sum(r[key] for r in controls)/sum(r['decisions'] for r in controls)
        estimates[key] = total
    stress = 12288*2400  # extra three 4 KiB pages per physical panel
    for name in visits:
        sub = [r for r in rows if r['actor'] == name]
        if name in ('original','deep'):
            stress += 4800*24*141*(max(r['raw']/r['decisions'] for r in sub)
                                   + max(r['offline']/ref[r['arm']] for r in sub))
        else:
            stress += 4800*141*max(r['size']/r['decisions'] for r in sub)
    return dict(historical_exposure=estimates, longest_trace_stress_bytes=round(stress),
                uncompressed_numeric_ceiling=240000*(141*(48+3+24+1+24)+100+5+32))


def benchmark(root):
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        out = Path(tmp)
        starts = []
        for seed in FIXTURES:
            if native(seed, 0, fixture=True).cfg.feeder_spread == 1:
                starts.append(seed)
            if len(starts) == 8:
                break
        path = database(out, 0)
        rows = []
        with open_shard(path, dict(fixture=True), write=True, expected='new') as log:
            for arm in ('A', 'C1', 'C3', 'C4'):
                worlds = [native(seed, i, fixture=True).view(arm)
                          for seed in starts for i in indices(arm)]
                for name in ('teacher', 'uniform', 'original', 'deep'):
                    ep = synthetic(name)
                    neural = name in ('original', 'deep')
                    t, cpu = time.monotonic(), time.process_time()
                    initial = path.stat().st_size
                    raw = raw_panel(worlds, ep, neural=neural)
                    a = validate_raw(raw, [s.condition['parent_energy'] for s in worlds], neural)
                    append(log, 'raw/'+arm+'/'+name, {'fixture': True}, raw)
                    if name == 'teacher':
                        ref = a
                    offline = score(a, ref, ep, neural=neural, anchor=arm == 'A')
                    check_score(offline, a, ref, neural, name == 'teacher')
                    append(log, 'score/'+arm+'/'+name, {'fixture': True}, offline)
                    rows.append(dict(arm=arm, actor=name, families=len(worlds), decisions=len(a['x']),
                                     size=path.stat().st_size-initial, raw=len(raw), offline=len(offline),
                                     elapsed=time.monotonic()-t, cpu=time.process_time()-cpu))
            head = log.head
        cert = backup(out, 0, head)
        restored = out/'restored'
        restored.mkdir()
        if restore(out/'backup-0', cert, restored) != head:
            raise ValueError('restore failed')
        return dict(fixture_seeds=starts, panels=rows, journal_bytes=path.stat().st_size,
                    projection=project(rows),
                    peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    restored=True, space=capacity(root))


if __name__ == '__main__':
    print(json.dumps(benchmark(Path(tempfile.gettempdir())), indent=2))
