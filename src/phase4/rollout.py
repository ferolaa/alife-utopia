"""Autonomous collection. No demonstration pool, teacher reference or offline labels."""
from copy import deepcopy
import numpy as np
import torch

from bc.artifacts import frozen
from bc.data import observations
from bc.evaluation import Greedy, LogitRecorder
from dagger.storage import pack, unpack
from v2.data import RewardConfig
from v2.environment import collect
from .plan import require

# Per-tick bits. Record pre-eat crowd exposure for an independent energy audit.
P_FEED, Q_FEED, ATTENDED, CARE, P_NEAR, Q_NEAR = (1, 2, 4, 8, 16, 32)


def family(start, actor):
    """One cloned native trajectory, including fatal actions. No extra RNG draws."""
    start.check()
    cfg, w = start.cfg, deepcopy(start.world)
    parent, pup = w.agents
    actors = (parent, pup)
    mask = np.zeros(100, np.uint8)
    gains = np.zeros((2, 2), np.float64)
    death = [0, 0]
    clock = 0
    debt = 0
    movers = []
    original = w.take_food

    def eat(x, y):
        role = movers.pop(0)
        a = actors[role]
        require((a.x, a.y) == (x, y) and a.neighbours in (0, 1), 'unexpected feed call')
        if a.neighbours:
            mask[clock] |= (P_NEAR, Q_NEAR)[role]
        result = original(x, y)
        if result:
            mask[clock] |= (P_FEED, Q_FEED)[role]
            gains[role, int(clock >= 60)] += min(cfg.energy_from_food, cfg.energy_max-a.energy)
        return result

    def observe(world, tick, stage):
        nonlocal clock, debt
        if stage == 'before':
            clock = tick
            movers[:] = [j for j, a in enumerate(actors) if a.alive and a.age+1 >= a.dependent_until]
            if pup.alive and pup.age+1 < pup.dependent_until:
                mask[tick] |= CARE
            debt = pup.neglect_suffered
        else:
            require(not movers, 'missing consumption call')
            if mask[tick] & CARE and pup.neglect_suffered == debt:
                mask[tick] |= ATTENDED
            for j, a in enumerate(actors):
                if not a.alive and not death[j]:
                    death[j] = tick+1
                    require(a.cause_of_death == ('starvation', 'neglect')[j], 'unexpected death')

    w.take_food = eat
    try:
        ep = collect(cfg, actor, start.seed, RewardConfig('offspring'), action_seed=start.seed,
                     initial=lambda c, s: (w, w.rng), observer=observe)
    finally:
        w.take_food = original
    m = ep.metrics
    require(not ep.truncated and ep.horizon == 100 and not m['births'] and not m['cap_rejections']
            and m['care_ticks'] == np.count_nonzero(mask & CARE)
            and m['attended_ticks'] == np.count_nonzero(mask & ATTENDED)
            and m['independent_offspring'] == int(pup.alive)
            and [parent.alive, pup.alive] == [not t for t in death], 'native outcome drift')
    facts = (*death, m['elapsed_ticks'], int(pup.alive), int(parent.alive))
    return ep, mask, facts, gains


def raw_panel(starts, endpoint, *, neural):
    """All starts were authenticated against the admitted manifest before dispatch."""
    traces, events, outcomes, energy = [], [], [], []
    actor = endpoint.actor
    with frozen(actor) as identity:
        require(identity == endpoint.weights, 'wrong controller')
        if neural:
            recorder = LogitRecorder(actor)
            actor = Greedy(recorder)
        for s in starts:
            ep, mask, facts, gains = family(s, actor)
            require(ep.initial_hash == s.identity()['legacy'] and ep.world_seed == ep.action_seed == s.seed,
                    'different cloned world')
            traces.extend(ep.transitions)
            events.append(mask)
            outcomes.append(facts)
            energy.append(gains)
    cols = {k: np.fromiter((getattr(t, k) for t in traces), np.uint8)
            for k in ('tick', 'agent', 'action')}
    cols.update(x=observations(traces).numpy(), events=np.stack(events),
                facts=np.array(outcomes, np.uint8), gains=np.stack(energy))
    if neural:
        cols['logits'] = torch.cat(recorder.batches).numpy()
    return pack(cols)


def slices(raw):
    pos = 0
    for p, q, *_ in raw['facts'].tolist():
        end = pos+(p or 100)+(0 if q else 41)
        yield slice(pos, end)
        pos = end
    require(pos == len(raw['action']), 'incorrect total decisions')


def check_events(mask, facts, gains, start_energy):
    """Replay energy and debt arithmetic from realized events, without a simulator."""
    p, q, elapsed, independent, alive = map(int, facts)
    require(0 <= p <= 100 and 0 <= q <= 59 and elapsed == max(p or 100, q or 100)
            and independent == int(q == 0) and alive == int(p == 0), 'inconsistent fates')
    require(np.all(mask < 64), 'invalid event bits')
    nears = [P_NEAR, Q_NEAR]
    expected = np.zeros((2, 2), dtype=float)
    for j, (begin, end, energy) in enumerate([(0, p or 100, float(start_energy)),
                                                (59, 59 if q else 100, 18.)]):
        forbidden = (P_FEED, Q_FEED)[j] | nears[j]
        require(not np.any(mask[:begin] & forbidden) and not np.any(mask[end:] & forbidden),
                'event outside adult exposure')
        for tick in range(begin, end):
            bits = int(mask[tick])
            energy -= .25
            if bits & nears[j]:
                energy -= .025
            if bits & (1 << j):
                expected[j, int(tick >= 60)] += min(12., 60.-energy)
                energy = min(60., energy+12.)
            require((energy <= 0) == (j == 0 and tick+1 == p), 'starvation time mismatch')
    require(np.allclose(gains, expected, rtol=0, atol=1e-10), 'energy accounting mismatch')
    n = q or 59
    require(np.all(mask[:n] & CARE) and not np.any(mask[n:] & (CARE | ATTENDED))
            and (not p or not np.any(mask[p-1:] & ATTENDED)), 'care timing mismatch')
    debt = 0
    for tick, b in enumerate(mask[:n]):
        debt = max(0, debt+(-1 if b & ATTENDED else 1))
        require((debt > 25) == (tick+1 == q), 'neglect debt mismatch')


def validate_raw(body, energies, neural):
    r, _ = unpack(body)
    n, f = len(r['action']), len(energies)
    want = dict(tick=(n,), agent=(n,), action=(n,), facts=(f, 5), x=(n, 12),
                events=(f, 100), gains=(f, 2, 2))
    if neural:
        want['logits'] = (n, 6)
    require(set(want) == set(r) and n > 0, 'unexpected trace fields')
    for k, shape in want.items():
        dtype = dict(x=np.float32, logits=np.float32, gains=np.float64).get(k, np.uint8)
        require(r[k].shape == shape and r[k].dtype == dtype and np.isfinite(r[k]).all(),
                f'bad trace column {k}')
    require((r['action'] < 6).all() and (r['agent'] <= 1).all()
            and (not neural or np.array_equal(r['logits'].argmax(1), r['action'])),
            'invalid actions')
    for i, sl in enumerate(slices(r)):
        p, q, *_ = r['facts'][i].tolist()
        a, t = r['agent'][sl], r['tick'][sl].astype(int)
        require(np.all(np.diff(2*t+a) > 0) and np.array_equal(t[a == 0], np.arange(p or 100))
                and np.array_equal(t[a == 1], np.arange(59, 59 if q else 100)), 'actor clock')
        check_events(r['events'][i], r['facts'][i], r['gains'][i], energies[i])
    return r
