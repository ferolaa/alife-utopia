"""Descriptive audit of saved demonstrations. No world construction or learning."""
from collections import Counter, defaultdict

import torch

from brain import ACTIONS
from v2.care_task import direction, summarize_care
from .artifacts import digest, new_output, write_json
from .data import frequencies, load_dataset
from .metrics import conflict_targets, overlap, rate


def label_consistency(x, y):
    if len(x) != len(y) or x.dtype != torch.float32:
        raise ValueError('expected aligned float32 observations and labels')
    labels = defaultdict(Counter)
    for row, action in zip(x.numpy(), y.tolist(), strict=True):
        labels[row.tobytes()][action] += 1
    ambiguous = [sum(c.values()) for c in labels.values() if len(c) > 1]
    return dict(decisions=len(y), unique=len(labels), conflicting_identities=len(ambiguous),
                decisions_with_conflicting_labels=sum(ambiguous),
                singleton_identities=sum(sum(c.values()) == 1 for c in labels.values()),
                largest_multiplicity=max((sum(c.values()) for c in labels.values()), default=0))


def geometry(world):
    initial = world['initial_conditions']
    config = initial['config']
    x, y = initial['pup_position']
    fx, fy = initial['feeders'][0]
    bearing = ACTIONS[direction(fx-x, fy-y)]
    return dict(size=config['width'], boundary='torus' if config['wrap_edges'] else 'walls',
                spread=config['feeder_spread'], direction=bearing, nest=[x, y])


def physical_map(world):
    initial = world['initial_conditions']
    return digest({k: initial[k] for k in ('config', 'nests', 'feeders', 'food')})


def outcomes(worlds):
    records = [w['outcome'] for w in worlds]
    for w, r in zip(worlds, records, strict=True):
        if (r['outcome_followup_ticks'] != 100 or w['decisions'] != r['adult_decisions']
                or r['parent_adult_decisions'] + r['pup_adult_decisions'] != w['decisions']
                or r['parent_alive_at_independence'] + r['posthumous_independence'] != r['independent']
                or r['attended_ticks'] > r['care_ticks']):
            raise ValueError('inconsistent teacher follow-up')
    totals = summarize_care(records)
    n = len(worlds)
    joint = sum(r['independent'] and r['parent_alive'] and r['pup_alive'] for r in records)
    pup_actions = sum(r['pup_adult_decisions'] for r in records)
    return dict(totals, joint_survival=joint, joint_survival_fraction=rate(joint, n),
                parent_adult_decisions=sum(r['parent_adult_decisions'] for r in records),
                pup_adult_decisions=pup_actions,
                pup_feeds_per_adult_decision=rate(totals['pup_feeds'], pup_actions),
                fed_pup_trial_count=sum(r['pup_feeds'] > 0 for r in records))


def conflict_counts(goals, y):
    mask = goals[:, 0] >= 0
    food = int((goals[mask, 0] == y[mask]).sum())
    care = int((goals[mask, 1] == y[mask]).sum())
    n = int(mask.sum())
    return dict(decisions=len(y), conflicts=n, fraction=rate(n, len(y)),
                chose_food=food, chose_care=care, other=n-food-care,
                both_require_movement=int((goals > 0).all(1).sum()))


def split_audit(data):
    worlds, x, y = data.worlds, data.x, data.y
    seeds, conditions = {}, defaultdict(list)
    for w in worlds:
        seed = w['world_seed']
        g = geometry(w)
        if seeds.setdefault(seed, g) != g:
            raise ValueError('geometry changed within seed')
        c = w['condition']
        conditions[(c['food_distance'], c['parent_energy'], c['parent_distance'])].append(w)
    by_seed = [dict(seed=s, **g, **outcomes([w for w in worlds if w['world_seed'] == s]))
               for s, g in seeds.items()]
    by_condition = [dict(**group[0]['condition'], **outcomes(group)) for group in conditions.values()]
    groups = {field: {str(v): outcomes([w for w in worlds if w['condition'][field] == v])
                      for v in sorted({w['condition'][field] for w in worlds})}
              for field in worlds[0]['condition']}
    hist = frequencies(y)
    present = [n for n in hist.values() if n]
    goals = conflict_targets(x)
    totals = outcomes(worlds)
    roles = {}
    for i, name in enumerate(('parent', 'pup')):
        mask = data.agent == i
        if int(mask.sum()) != totals[f'{name}_adult_decisions']:
            raise ValueError('inconsistent role exposure')
        roles[name] = dict(actions=frequencies(y[mask]), **conflict_counts(goals[mask], y[mask]),
                           unique_observations=label_consistency(x[mask], y[mask])['unique'])
    energy = x[:, 3]
    return dict(families=len(worlds), geometry_seeds=len(seeds), conditions=len(conditions),
                distinct_layouts=len({digest(g) for g in seeds.values()}),
                distinct_initial_maps=len({physical_map(w) for w in worlds}),
                distinct_initial_fingerprints=len({w['initial_hash'] for w in worlds}),
                geometry_seed_counts={k: dict(Counter(str(g[k]) for g in seeds.values()))
                                      for k in ('size', 'boundary', 'spread', 'direction')},
                by_seed=by_seed, by_condition=by_condition, by_factor=groups,
                teacher=totals, observations=label_consistency(x, y), roles=roles, actions=hist,
                movements=sum(hist[a] for a in ACTIONS[1:5]),
                majority_fraction=max(present)/len(y),
                largest_to_smallest_observed=max(present)/min(present),
                absent_actions=[a for a, n in hist.items() if not n],
                normalized_energy=dict(min=float(energy.min()), max=float(energy.max()),
                                       below_015=int((energy < .15).sum()),
                                       from_015_to_below_040=int(((energy >= .15) & (energy < .4)).sum()),
                                       at_least_040=int((energy >= .4).sum())),
                conflict=conflict_counts(goals, y))


def audit_dataset(dataset, output):
    identity, splits = load_dataset(dataset)
    train, held = splits['train'], splits['heldout']
    seen, counts = overlap(train.x, held.x)
    _, reverse = overlap(held.x, train.x)
    combined = label_consistency(torch.cat([train.x, held.x]), torch.cat([train.y, held.y]))
    shared = {}
    for name, key in [('seed', lambda w: w['world_seed']), ('layout', lambda w: digest(geometry(w))),
                      ('map', physical_map), ('initial_fingerprint', lambda w: w['initial_hash'])]:
        shared[name] = len({key(w) for w in train.worlds} & {key(w) for w in held.worlds})
    report = dict(dataset_sha256=identity, **{s: split_audit(d) for s, d in splits.items()},
                  combined=combined, shared=shared, heldout_against_train=counts,
                  train_against_heldout=reverse, heldout_seen_actions=frequencies(held.y[seen]),
                  heldout_unseen_actions=frequencies(held.y[~seen]))
    write_json(new_output(output)/'audit.json', report)
    return identity
